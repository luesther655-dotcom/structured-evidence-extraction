"""Score document-level status and reference-paragraph hits in five frozen groups."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"ecology_delivery"))
import evaluate as base

CLASSES=("new","prior","computed","ai")
FLAGS={"y":"yes","n":"no","u":"unclear"}

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def read_reference(path,docs):
    data={}
    with path.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            line=int(row["line"])
            if line in data:
                raise ValueError(f"Duplicate article reference at line {line}")
            if line not in docs:
                raise ValueError(f"Unrequested article reference at line {line}")
            raw=docs[line]["content"]["paragraphs"]
            valid={e["paragraph_idx"] for e in raw if (e.get("paragraph") or "").strip()}
            pairs={}
            for k,letter in zip(CLASSES,row["status"],strict=True):
                expected=FLAGS[letter]
                ids={int(x) for x in row[k].strip().split(",") if x}
                if (expected=="yes")!=bool(ids) or not ids<=valid:
                    raise ValueError(f"Invalid reference for line {line}, {k}: {expected}, {ids-valid}")
                pairs[k]=(expected,ids)
            data[line]=pairs
    if set(data)!=set(docs):
        raise ValueError(f"Missing reference rows: {sorted(set(docs)-set(data))}")
    return data

def score_group(run, group, ids, docs, gold):
    path=run/f"{group}.jsonl"
    records=base.read_outputs([path])
    if set(records)!=set(ids):
        raise ValueError(f"Unexpected document IDs in {path}")
    stats=json.loads(path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    assert stats["docs"]==len(ids)==20
    counters={k:Counter() for k in CLASSES}
    judgments={}
    for i in ids:
        output=records[i]
        base.verify_record(output,docs[i])
        retrieved={p["paragraph_idx"] for p in output["selected"]}
        extraction=output.get("extraction") or {}
        row={}
        for k in CLASSES:
            expected, anchors=gold[i][k]
            field=extraction.get(k,{})
            actual=field.get("status","error")
            evidence={p["paragraph_idx"] for item in field.get("items",[]) for p in item["evidence"]}
            c=counters[k]
            c[f"{expected}/{actual}"]+=1
            c["correct"]+=expected==actual
            c["positives"]+=expected=="yes"
            c["hits"]+=bool(anchors & retrieved)
            c["supported"]+=bool(anchors & evidence) and actual=="yes"
            row[k]={"expected":expected,"actual":actual,"reference_hit":bool(anchors & retrieved),
                    "linked_reference_hit":bool(anchors & evidence) and actual=="yes"}
        judgments[str(i)]=row
    totals=sum(counters.values(),Counter())
    return dict(
        n=len(ids),
        accuracy=totals["correct"]/(len(ids)*len(CLASSES)),
        correct_fields=totals["correct"],
        total_fields=len(ids)*len(CLASSES),
        joint_accuracy=sum(all(x["expected"]==x["actual"] for x in row.values()) for row in judgments.values())/len(ids),
        reference_hit_rate=totals["hits"]/totals["positives"],
        supported_positive_rate=totals["supported"]/totals["positives"],
        positive_fields=totals["positives"],
        seconds=stats["run_s"], read_seconds=stats["read_s"], init_seconds=stats["init_s"],
        valid=sum(not r.get("error") for r in records.values()),
        algorithm=stats["algorithm"], by_field=counters, judgments=judgments,
    )

def score_runs(input_path, manifest_path, gold_path, runs):
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    assert digest(input_path)==manifest["input_sha256"]
    groups=manifest["groups"]
    target={i for ids in groups.values() for i in ids}
    assert len(groups)==5 and len(target)==100 and all(len(ids)==20 for ids in groups.values())
    docs={i:d for i,d in base.read_rows(input_path) if i in target}
    assert {str(i):d["uuid"] for i,d in docs.items()}==manifest["uuids"]
    gold=read_reference(gold_path,docs)
    algorithms={}
    for run in runs:
        scores={g:score_group(run,g,ids,docs,gold) for g,ids in groups.items()}
        names={r["algorithm"] for r in scores.values()}
        assert len(names)==1
        algorithms.setdefault(names.pop(),[]).append(scores)
    result={}
    for name, reps in algorithms.items():
        merged={}
        for group in groups:
            merged[group]={m:statistics.mean(x[group][m] for x in reps)
                           for m in ("accuracy","reference_hit_rate","supported_positive_rate","seconds","valid")}
        acc=[x["accuracy"] for x in merged.values()]
        hit=[x["reference_hit_rate"] for x in merged.values()]
        result[name]=dict(accuracy_mean=statistics.mean(acc),accuracy_sample_std=statistics.stdev(acc),
                          accuracy_max_deviation=max(abs(x-statistics.mean(acc)) for x in acc),
                          hit_mean=statistics.mean(hit),hit_sample_std=statistics.stdev(hit),
                          group_seconds=statistics.mean(x["seconds"] for x in merged.values()),
                          sum_seconds=sum(x["seconds"] for x in merged.values()),
                          group=merged,repetitions=reps)
        print(name,"accuracy",round(statistics.mean(acc)*100,2),"sd pp",round(statistics.stdev(acc)*100,2),
              "evidence",round(statistics.mean(hit)*100,2),"time s",round(result[name]["sum_seconds"],2))
    return dict(seed=manifest["seed"],input_sha256=manifest["input_sha256"],
                reference_sha256=digest(gold_path),algorithms=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--gold",type=Path,required=True)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    base.write_json(args.output,score_runs(args.input,args.manifest,args.gold,args.runs))

if __name__=="__main__":
    main()
