"""Create local article review material without consulting any model predictions."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"ecology_iteration"))
import replay

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    group_by_line={i:k for k, ids in manifest["groups"].items() for i in ids}
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    base=replay.base
    summaries={k:[] for k in manifest["groups"]}
    for i,record in base.read_rows(ROOT/"date_ecology_v3(1).jsonl"):
        if i not in group_by_line:
            continue
        title=base.get_metadata(i,record)["title"]
        excerpts=base.index_paper(record)
        header=f"{i} | {title} | BODY: {record['content'].get('title') or '[untitled]'}"
        raw=[header]+[f"{e['paragraph_idx']:>4} | {e['section']} | "+' '.join(e["text"].split()) for e in excerpts]
        (out/f"{i}.txt").write_text("\n".join(raw),encoding="utf-8")
        summary=[header]
        abstracts=[e for e in excerpts if e["type"]=="abstract" and not replay.BOILER.search(e["text"][:230])]
        if abstracts:
            abstract=' '.join(x["text"].strip() for x in abstracts)
            summary.append(f"p{abstracts[0]['paragraph_idx']} abstract | "+' '.join(abstract.split())[:620])
        rest=[e for e in excerpts if e["type"]!="abstract" and not base.NON_EVIDENCE.search(e["section"])]
        by_field=[sorted(rest,key=lambda e: (-replay.relation_score(e)[k], e["id"])) for k in range(4)]
        visited=set()
        for k in (1,0,2,3):
            for e in by_field[k][:2]:
                weight=replay.relation_score(e)[k]
                if e["id"] in visited or weight < ({0:3.2,1:3.3,2:3.9,3:3.3}[k]):
                    continue
                summary.append(f"p{e['paragraph_idx']} {'NPCA'[k]} {e['section']} | "+' '.join(e["text"].split())[:340])
                visited.add(e["id"])
                break
        if len(summary)==1:
            summary.extend(x[:380] for x in raw[1:3])
        summaries[group_by_line[i]].append('\n'.join(summary))
    for group,records in summaries.items():
        (out/f"{group}.txt").write_text("\n\n".join(records),encoding="utf-8")

if __name__=="__main__":
    main()
