"""Batch the selected evidence extraction algorithm over the full corpus."""
import argparse
from pathlib import Path

import replay

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--variant",choices=["baseline","renderguard","shortguard"],required=True)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args = parser.parse_args()
    if not 0<=args.shard<args.shards:
        parser.error("shard must be in [0, shards)")
    base = replay.base
    base.select = replay.select_short if args.variant=="shortguard" else replay.ORIGINAL_SELECT
    if args.variant != "baseline":
        base.render = replay.render_lean
        base.validate = replay.validate_guarded
    args.output.parent.mkdir(parents=True,exist_ok=True)
    more = dict(mode="evidence", compare=False, benchmark=False, smoke=False, limit=None,
                context=32768, max_output=1600, gpu_fraction=.90,tensor_parallel=1,eager=False)
    base.run(argparse.Namespace(**more,**vars(args)))

if __name__=="__main__":
    main()
