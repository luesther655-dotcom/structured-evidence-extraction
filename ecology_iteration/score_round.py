"""Score a finite set of round variants against frozen, document-level labels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"ecology_delivery"))
import evaluate as original

def score_variant(run_files, docs, gold, groups):
    repeated = []
    individuals = []
    for path in run_files:
        records = original.read_outputs([path])
        assert set(records) == set(gold), path
        timing = json.loads(path.with_suffix(".metrics.json").read_text())
        assert timing["docs"] == len(gold)
        answers = {}
        for i,r in records.items():
            original.verify_record(r, docs[i])
            original.recover_inline(r, docs[i])
            answers[i] = original.score_doc(gold[i],r)
        individuals.append(answers)
        repeated.append(dict(
            by_group={g: original.aggregate([answers[i] for i in ids]) for g,ids in groups.items()},
            mean_input=statistics.mean(v["input_tokens"] for v in records.values()),
            mean_output=statistics.mean(v["output_tokens"] for v in records.values()),
            valid=sum(not r.get("error") for r in records.values()),
            timing=timing))
    def metric(group,key):
        return statistics.mean(x["by_group"][group][key] for x in repeated)
    aggregate = {}
    for group in groups:
        total=metric(group,"gold_items")
        aggregate[group]=dict(
            status_accuracy=metric(group,"status_accuracy"),
            joint_accuracy=metric(group,"joint_accuracy"),
            reference_recall=metric(group,"reference_paragraphs_retrieved")/total if total else None,
            supported_item_recall=metric(group,"reference_paragraphs_linked")/total if total else None,
            item_f1=statistics.mean(x["by_group"][group]["item"]["f1"] or 0 for x in repeated),
            citation_hits=metric(group,"cited_items"), citation_total=metric(group,"expected_citations"),
        )
    return dict(by_group=aggregate, seconds=statistics.mean(x["timing"]["run_s"] for x in repeated),
                repetitions=repeated, per_doc=individuals,
                mean_input=statistics.mean(x["mean_input"] for x in repeated),
                mean_output=statistics.mean(x["mean_output"] for x in repeated))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--gold",type=Path,required=True)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    groups=json.loads(args.manifest.read_text())["groups"]
    original.BENCHMARK_IDS=groups["fixed"]+groups["random"]
    gold=original.load_gold(args.gold)
    docs={i:d for i,d in original.read_rows(args.input) if i in gold}
    for i,record in gold.items():
        for item in [j for v in record["items"].values() for j in v]:
            valid={p["paragraph_idx"] for p in docs[i]["content"]["paragraphs"] if p.get("paragraph")}
            assert set(item["paragraphs"]) <= valid, (i,item["paragraphs"] , sorted(set(item["paragraphs"])-valid))
    variant_paths=defaultdict(list)
    for route in args.runs:
        for path in sorted(route.glob("*.jsonl")):
            if ".partial" not in path.name:
                variant_paths[path.stem].append(path)
    assert "baseline" in variant_paths
    results={}
    for key,paths in variant_paths.items():
        assert len(paths)==len(args.runs), paths
        results[key]=score_variant(paths,docs,gold,groups)
    original.write_json(args.output,results)
    for key,x in results.items():
        print(key, f'{x["seconds"]:.2f}s', [round(r["timing"]["run_s"],3) for r in x["repetitions"]])
        for group,m in x["by_group"].items():
            print(' ',group, {k: round(v,4) if isinstance(v,float) else v for k,v in m.items()})
        print("  tokens",x["mean_input"],x["mean_output"])
if __name__=="__main__":
    main()
