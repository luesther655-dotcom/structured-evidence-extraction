"""Verify full-corpus extraction, attach source identity flags, and record timing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"ecology_delivery"))
import evaluate as original

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--gold",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    groups=json.loads(args.manifest.read_text(encoding="utf-8"))["groups"]
    original.BENCHMARK_IDS=groups["fixed"]+groups["random"]
    gold=original.load_gold(args.gold)
    rows=original.read_outputs(sorted(args.runs.glob("evidence_*.jsonl")))
    workers=[json.loads(p.read_text()) for p in sorted(args.runs.glob("evidence_*.metrics.json"))]
    assert len(workers)==4 and {w["shard"] for w in workers}==set(range(4))
    assert all(w["docs"]==250 and w.get("max_concurrent_sequences",w["batch_size"])==32 for w in workers)
    assert set(rows)==set(range(1,1001))
    assert all(rows[i]["variant"]=="evidence" for i in rows)
    answers={}
    recovered=0
    begin=time.perf_counter()
    dispositions=Counter()
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/"full_extraction.jsonl"
    temporary=target.with_suffix(".partial")
    with temporary.open("w",encoding="utf-8") as fout:
        count=0
        for i,d in original.read_rows(args.input):
            r=rows[i]
            original.verify_record(r,d)
            recovered += original.recover_inline(r,d)
            count+=1
            if i in gold:
                answers[i]=original.score_doc(gold[i],r)
            review=original.identify(d)
            disposition=("metadata_conflict" if i==407 else "generation_error" if r.get("error")
                         else "metadata_review" if review["review"] else "extracted")
            dispositions[disposition]+=1
            result=dict(line=i,uuid=r["uuid"],title=r["title"],declared_doi=r["doi"],
                        disposition=disposition,identity_check=review,
                        evidence_input=r["selected"],error=r.get("error"),validation=r.get("validation"),
                        extraction=r.get("extraction") if disposition not in {"metadata_conflict","generation_error"} else None)
            for field in (result["extraction"] or {}).values():
                for item in field["items"]:
                    for evidence in item["evidence"]:
                        evidence.pop("text",None)
            fout.write(json.dumps(result,ensure_ascii=False)+"\n")
        assert count==1000
    temporary.replace(target)
    sec=max(w["finished_unix"] for w in workers)-min(w["started_unix"] for w in workers)
    original_baseline=json.loads((ROOT/"ecology_delivery/evaluation.json").read_text(encoding="utf-8"))
    with args.input.open("rb") as source:
        sha=hashlib.file_digest(source,"sha256").hexdigest()
    assert sha==original_baseline["input_sha256"]
    by_group={g:original.aggregate([answers[i] for i in ids]) for g,ids in groups.items()}
    data=dict(variant=args.runs.name,sha256=sha,summary=original.describe(list(rows.values())),
              batch_seconds=sec,previous_full_seconds=original_baseline["production"]["parallel_window_s"],
              throughput=len(rows)/sec,dispositions=dict(dispositions),source_citations_recovered=recovered,
              local_verification_seconds=time.perf_counter()-begin,by_group=by_group,
              workers=workers,per_doc=answers)
    original.write_json(args.output/"full_results.json",data)
    print("time",sec,"baseline",data["previous_full_seconds"],dict(dispositions))
    for g,x in by_group.items():
        print(g,x["status_accuracy"],x["reference_paragraphs_retrieved"],x["gold_items"],x["item"]["f1"])

if __name__=="__main__":
    main()
