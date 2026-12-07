"""Run extraction with prefix caching and continuous scheduling on each card."""
import argparse
from pathlib import Path
import json
import time

import replay

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--variant",choices=["baseline","continuous"],required=True)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args=parser.parse_args()
    if not 0<=args.shard<args.shards:
        parser.error("invalid shard")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    base=replay.base
    benchmark=args.manifest is not None
    if benchmark:
        groups=json.loads(args.manifest.read_text(encoding="utf-8"))["groups"]
        base.BENCHMARK_IDS=groups["fixed"]+groups["random"]
        assert len(groups["fixed"])==10 and len(groups["random"])==30 and len(set(base.BENCHMARK_IDS))==40
    fast=args.variant=="continuous"
    if fast:
        base.render=replay.render_lean
        base.validate=replay.validate_guarded
    context=32768
    max_items=8 if benchmark else 32
    posted_batch=(len(base.BENCHMARK_IDS) if benchmark else 250) if fast else max_items
    tokenizer=AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tick=time.perf_counter()
    model=LLM(model=args.model,dtype="bfloat16",max_model_len=context,gpu_memory_utilization=.90,
              tensor_parallel_size=1,enable_prefix_caching=fast,enforce_eager=False,
              seed=1130,max_num_seqs=max_items)
    init_seconds=time.perf_counter()-tick
    settings=dict(mode="evidence",compare=False,benchmark=benchmark,smoke=False,limit=None,
                  context=context,max_output=1600,gpu_fraction=.90,tensor_parallel=1,eager=False,batch=posted_batch)
    params=SamplingParams(temperature=0,max_tokens=1600,
                          structured_outputs=StructuredOutputsParams(json=replay.ORIGINAL_SCHEMA))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    base.run_variant(argparse.Namespace(**settings,**vars(args)),tokenizer,model,params,init_seconds)
    p=args.output.with_suffix(".metrics.json")
    stats=json.loads(p.read_text(encoding="utf-8"))
    stats.update(prefix_cache=fast,max_concurrent_sequences=max_items,algorithm=args.variant)
    p.write_text(json.dumps(stats,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
