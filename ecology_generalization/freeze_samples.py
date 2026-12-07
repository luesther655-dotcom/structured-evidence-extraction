"""Freeze seeded development and final samples, keeping the final pool out of tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent.parent
FINAL_SEEDS = (11, 42, 999)
DEVELOPMENT_SEED = 2026120101

def make_groups(pool, seed):
    selected = random.Random(seed).sample(sorted(pool), 100)
    return {f"group_{i+1}":selected[20*i:20*(i+1)] for i in range(5)}

def store(path, content):
    payload = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Refusing to replace frozen sample manifest: {path}")
    path.write_text(payload, encoding="utf-8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round",type=int,default=1)
    args=parser.parse_args()
    if args.round < 1:
        parser.error("--round must be a positive integer")
    work = Path(__file__).resolve().parent
    input_path = ROOT / "date_ecology_v3(1).jsonl"
    ids = {}
    with input_path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            ids[i] = json.loads(line)["uuid"]
    assert len(ids) == len(set(ids.values())) == 1000
    with input_path.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    old = set()
    for i in range(1,4):
        source = ROOT / "ecology_iteration" / f"sample_manifest_round{i}.json"
        record = json.loads(source.read_text(encoding="utf-8"))
        for group in record["groups"].values():
            old.update(group)
        old.update(record["exclusions"])
    old.add(407)  # Previously confirmed wrong article-body association.
    eligible=set(ids)-old
    finals={}
    for seed in FINAL_SEEDS:
        groups=make_groups(eligible, seed)
        finals[seed]=groups
        store(work / f"final_manifest_{seed}.json",
              dict(stage="final", seed=seed, input_sha256=digest, pool_size=len(eligible), groups=groups,
                   uuids={str(i):ids[i] for group in groups.values() for i in group}))
    final_union={i for groups in finals.values() for group in groups.values() for i in group}
    remaining=eligible-final_union
    candidate_pool=remaining
    if args.round>=3:
        prior_docs=set()
        for number in range(1,args.round):
            previous=work/f"dev_manifest_{number:02d}.json"
            if previous.is_file():
                prior_groups=json.loads(previous.read_text(encoding="utf-8"))["groups"]
                prior_docs.update(i for group in prior_groups.values() for i in group)
        unseen=remaining-prior_docs
        if len(unseen)>=100:
            candidate_pool=unseen
    seed=DEVELOPMENT_SEED+args.round-1
    groups=make_groups(candidate_pool,seed)
    assert not final_union & {i for group in groups.values() for i in group}
    store(work / f"dev_manifest_{args.round:02d}.json",
          dict(stage="development", seed=seed, input_sha256=digest, pool_size=len(candidate_pool),
               groups=groups, uuids={str(i):ids[i] for group in groups.values() for i in group}))
    print(f"Final pool: {len(eligible)} eligible records, {len(final_union)} unique held-out records.")
    print(f"Development pool: {len(candidate_pool)} eligible records, {len(groups)} disjoint groups of 20.")
if __name__=="__main__":
    main()
