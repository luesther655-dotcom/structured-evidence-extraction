#!/usr/bin/env bash
set -euo pipefail

if (( $# < 6 )); then
    echo 'usage: run_full_candidate.sh PYTHON INPUT MODEL VARIANT BASELINE OUTPUT [--tensor-parallel=1|2|4] [run_groups options]' >&2
    exit 2
fi

python_bin=$1
input=$2
model=$3
variant=$4
baseline=$5
output=$6
shift 6
script_dir=$(cd "$(dirname "$0")" && pwd)
tensor_parallel=1
if [[ "${1-}" == --tensor-parallel=* ]]; then
    tensor_parallel=${1#*=}
    shift
fi
if [[ "$tensor_parallel" != 1 && "$tensor_parallel" != 2 && "$tensor_parallel" != 4 ]]; then
    echo 'Tensor parallelism must be 1, 2, or 4.' >&2
    exit 2
fi
replicas=$((4 / tensor_parallel))

if [[ ! -f "$input" || ! -f "$baseline" ]]; then
    echo 'The corpus and released timing reference must be readable files.' >&2
    exit 2
fi
for option in "$@"; do
    case "$option" in
        --manifest|--manifest=*|--smoke)
            echo 'Sampling options are unavailable during a full-corpus run.' >&2
            exit 2
            ;;
        --tensor-parallel|--tensor-parallel=*)
            echo 'Pass --tensor-parallel=N immediately after OUTPUT.' >&2
            exit 2
            ;;
    esac
done

for gpu in 0 1 2 3; do
    name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
    usage=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ "$name" != *L40S* || -n "$usage" ]]; then
        echo "Expected four free L40S workers. GPU $gpu is unavailable." >&2
        exit 1
    fi
done

mkdir -- "$output"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
jobs=()
for (( shard=0; shard<replicas; shard++ )); do
    devices=()
    for (( gpu=shard*tensor_parallel; gpu<(shard+1)*tensor_parallel; gpu++ )); do
        devices+=("$gpu")
    done
    visible_devices=$(IFS=,; echo "${devices[*]}")
    CUDA_VISIBLE_DEVICES="$visible_devices" "$python_bin" -u "$script_dir/run_groups.py" \
        "$@" --input "$input" --model "$model" --variant "$variant" \
        --tensor-parallel "$tensor_parallel" --shards "$replicas" --shard "$shard" \
        --output "$output" >"$output/evidence_$shard.log" 2>&1 &
    jobs+=("$!")
done
failed=0
for job in "${jobs[@]}"; do
    wait "$job" || failed=1
done
if (( failed )); then
    echo "A full-run worker failed. See $output/evidence_*.log." >&2
    exit 1
fi

"$python_bin" "$script_dir/check_full_budget.py" --input "$input" --runs "$output" \
    --baseline "$baseline" --output "$output/full_timing_report.json"
