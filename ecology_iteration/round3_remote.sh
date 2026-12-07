#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../deps"
# Activate your own Python environment before running this script.
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
for gpu in 0 1 2 3; do
    if [[ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]; then
        echo "GPU $gpu is already in use" >&2; exit 1
    fi
done
common=(--input '../date_ecology_v3(1).jsonl' --model "$HOME/models/Qwen/Qwen3-30B-A3B-FP8")
jobs=()
mkdir -p full_continuous
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$gpu" python -u run_continuous.py "${common[@]}" --variant continuous --shards 4 --shard "$gpu" --output "full_continuous/evidence_$gpu.jsonl" >"full_continuous/evidence_$gpu.log" 2>&1 &
    jobs+=("$!")
    echo "full GPU $gpu PID $!"
done
failed=0
for job in "${jobs[@]}"; do wait "$job" || failed=1; done
if (( failed )); then echo 'One or more full-corpus workers failed' >&2; fi
jobs=()
mkdir -p round3_a round3_b
for gpu in 0 1 2 3; do
    case "$gpu" in
        0) variant=baseline; rep=a;;
        1) variant=continuous; rep=a;;
        2) variant=baseline; rep=b;;
        3) variant=continuous; rep=b;;
    esac
    if [[ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]; then
        echo "GPU $gpu is already in use before benchmark" >&2
        failed=1; continue
    fi
    CUDA_VISIBLE_DEVICES="$gpu" python -u run_continuous.py "${common[@]}" --variant "$variant" --manifest sample_manifest_round3.json --output "round3_$rep/$variant.jsonl" >"round3_$rep/$variant.log" 2>&1 &
    jobs+=("$!")
    echo "benchmark GPU $gpu PID $!"
done
for job in "${jobs[@]}"; do wait "$job" || failed=1; done
exit "$failed"
