#!/usr/bin/env bash
# Run in the task directory with extract.py, the input JSONL and the dependency overlay.
set -euo pipefail
model=$1
env_dir=$2
shift 2
gpus=("$@")
if (( ${#gpus[@]} < 2 || ${#gpus[@]} > 4 )); then
    echo "Specify 2 to 4 exclusive GPU indices." >&2
    exit 1
fi
for idx in "${gpus[@]}"; do
    active=$(nvidia-smi -i "$idx" --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$active" ]]; then echo "GPU $idx already in use" >&2; exit 1; fi
done
export PATH="$env_dir/bin:$PATH"
export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
common=(--input 'date_ecology_v3(1).jsonl' --model "$model" --mode evidence --gpu-fraction 0.90 --context 32768)
pids=()
for shard in "${!gpus[@]}"; do
    (
        export CUDA_VISIBLE_DEVICES="${gpus[shard]}"
        python -u extract.py "${common[@]}" --shards "${#gpus[@]}" --shard "$shard" --output "evidence_$shard.jsonl"
        if (( shard == ${#gpus[@]} - 1 )); then
            python -u extract.py "${common[@]}" --compare --benchmark --batch 8 --output bench.jsonl >bench.log 2>&1
        fi
    ) </dev/null >"evidence_$shard.log" 2>&1 &
    pids+=("$!")
    echo "GPU ${gpus[shard]} process $!"
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
