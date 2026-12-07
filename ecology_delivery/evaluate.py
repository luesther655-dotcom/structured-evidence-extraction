"""Verify source pointers, join shards, and score benchmark variants."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import pathlib
import random
import re
import statistics
import unicodedata

from extract import BENCHMARK_IDS, CLASSES, read_rows, select, index_paper

MODES = ("abstract", "evidence", "full")
STATUS = {"y": "yes", "n": "no", "u": "unclear", "x": "excluded"}

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def load_gold(path):
    gold = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            i = int(row["line"])
            document = gold.setdefault(i, {"group": row["group"], "items": defaultdict(list)})
            if row["kind"] == "status":
                document["status"] = dict(zip(CLASSES, [STATUS[x] for x in row["status_or_item"]], strict=True))
            else:
                document["items"][row["kind"]].append(dict(name=row["status_or_item"],
                    alias=row["name_pattern"], paragraphs=[int(p) for p in row["paragraphs"].split(",")],
                    citation=row["source_citation"]))
    assert set(gold) == set(BENCHMARK_IDS)
    for doc in gold.values():
        for k in CLASSES:
            assert bool(doc["items"].get(k)) == (doc["status"][k] == "yes")
    return gold

def match_items(gold, predicted):
    # Maximum-cardinality, one-to-one identity matching using predefined aliases.
    # Prefer the reference location when a short alias fits multiple predictions.
    edges = {}
    for j, item in enumerate(gold):
        candidates = []
        for i, extraction in enumerate(predicted):
            text = extraction["name"] + " " + (extraction.get("source") or "")
            if re.search(item["alias"], text, re.I):
                overlap = bool(set(item["paragraphs"]) & evidence_indices(extraction))
                candidates.append((not overlap, i))
        edges[j] = [i for _, i in sorted(candidates)]
    owner = {}
    def assign(j, visited):
        for i in edges[j]:
            if i in visited:
                continue
            visited.add(i)
            if i not in owner or assign(owner[i], visited):
                owner[i] = j
                return True
        return False
    for j in sorted(edges, key=lambda j: len(edges[j])):
        assign(j, set())
    return {j: predicted[i] for i, j in owner.items()}

def evidence_indices(item):
    return {e["paragraph_idx"] for e in item["evidence"]}

def citation_match(pattern, item):
    return any(re.search(pattern, c.get("marker") or "", re.I)
               or re.search(pattern, c.get("author") or "", re.I)
               for c in item.get("citations", []))

# Use only explicit author-year source mentions within an already linked evidence slice.
INLINE_REF = re.compile(
    r"\([A-Z][\w?'-]+(?: et al\.)?,\s*(?:19|20)\d{2}[a-z]?\)"
    r"|\b[A-Z][\w?'-]+(?: et al\.)?\s+\((?:19|20)\d{2}[a-z]?\)"
)
PROVENANCE = re.compile(r"\b(?:obtained from|extracted from|downloaded from|"
                        r"provided by|commissioned by|drawn from|studied in|"
                        r"collected by|from (?:the|a)|data from|used the)\b", re.I)
DATA_WORDS = set("data dataset datasets study studies sample source system participants clinical information existing research analysis published records authors patients used author report generated from health public".split())

def recover_inline(row, doc):
    if row.get("error"):
        return 0
    added = 0
    for k in ("new", "prior", "computed"):
        for item in row["extraction"][k]["items"]:
            if item["citations"]:
                continue
            terms = words(item["name"] + " " + (item.get("source") or "")) - DATA_WORDS
            terms = {t for t in terms if len(t) >= 3}
            pool = {}
            for ev in item["evidence"]:
                original = doc["content"]["paragraphs"][ev["ordinal"]]["paragraph"]
                text = original[ev["start"]:ev["end"]]
                for m in INLINE_REF.finditer(text):
                    preceding = text[max(0,m.start()-230):m.start()]
                    if not PROVENANCE.search(preceding):
                        continue
                    marker = m.group()
                    overlap = terms & words(preceding + " " + marker)
                    if len(overlap) < 2:
                        continue
                    start, end = m.start()+ev["start"], m.end()+ev["start"]
                    ref = dict(id=None, marker=marker, ref_id=None, ref_index=None, author=None,
                               year=None, title=None, origin="inline_provenance",
                               paragraph_idx=ev["paragraph_idx"], ordinal=ev["ordinal"], start=start, end=end)
                    assert original[start:end] == marker
                    pool[marker] = ref
            if len(pool) == 1:
                item["citations"].append(next(iter(pool.values())))
                added += 1
    return added

def score_doc(ref, pred):
    extracted = pred.get("extraction") or {}
    retrieved = {p["paragraph_idx"] for p in pred["selected"]}
    answers = {}
    for k in CLASSES:
        got = extracted.get(k, {})
        exp = ref["items"].get(k, [])
        items = got.get("items", [])
        matched = match_items(exp, items)
        expected_citations = [j for j, x in enumerate(exp) if x["citation"]]
        answers[k] = dict(gold_status=ref["status"][k], predicted_status=got.get("status", "error"),
                          gold_items=len(exp), predicted_items=len(items), matched_items=len(matched),
                          matched_gold_names=[exp[j]["name"] for j in sorted(matched)],
                          reference_paragraphs_retrieved=sum(bool(set(x["paragraphs"]) & retrieved) for x in exp),
                          reference_paragraphs_linked=sum(bool(set(exp[j]["paragraphs"]) & evidence_indices(x))
                                                         for j, x in matched.items()),
                          expected_citations=len(expected_citations),
                          cited_items=sum(j in matched and citation_match(exp[j]["citation"], matched[j])
                                         for j in expected_citations))
    return answers

def quotient(n, d):
    return n / d if d else None

def prf(tp, fp, fn):
    return dict(precision=quotient(tp, tp+fp), recall=quotient(tp, tp+fn), f1=quotient(2*tp, 2*tp+fp+fn),
                tp=tp, fp=fp, fn=fn)

def aggregate(docs):
    by_field = {}
    for k in CLASSES:
        pairs = [(d[k]["gold_status"], d[k]["predicted_status"]) for d in docs]
        tp = pairs.count(("yes", "yes"))
        fp = sum(g != "yes" and p == "yes" for g,p in pairs)
        fn = sum(g == "yes" and p != "yes" for g,p in pairs)
        by_field[k] = dict(status_accuracy=quotient(sum(g==p for g,p in pairs), len(pairs)),
                           confusion={f"{g}/{p}": n for (g,p),n in sorted(Counter(pairs).items())},
                           positive=prf(tp, fp, fn))
    details = [f for d in docs for f in d.values()]
    total = {k: sum(row[k] for row in details) for k in ("gold_items", "predicted_items", "matched_items",
        "reference_paragraphs_retrieved", "reference_paragraphs_linked", "expected_citations", "cited_items")}
    tp, pred, gold = (total[k] for k in ("matched_items", "predicted_items", "gold_items"))
    accuracy = statistics.mean(v["status_accuracy"] for v in by_field.values())
    return dict(n=len(docs), status_accuracy=accuracy,
                joint_accuracy=sum(all(f["gold_status"]==f["predicted_status"] for f in d.values()) for d in docs)/len(docs),
                by_field=by_field, item=prf(tp, pred-tp, gold-tp), **total)

def interval_delta(reference, alternative, seed=1130):
    rng = random.Random(seed)
    keys = sorted(reference.keys())
    values = [sum(reference[i][k]["gold_status"]==reference[i][k]["predicted_status"]
                  for k in CLASSES)/len(CLASSES)
              - sum(alternative[i][k]["gold_status"]==alternative[i][k]["predicted_status"]
                    for k in CLASSES)/len(CLASSES) for i in keys]
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return [means[124], means[4874]]

def words(text):
    return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))

def identify(doc):
    content_title = doc["content"].get("title") or ""
    meta = doc["records"]["article"]
    a, b = words(content_title), words(meta.get("title") or "")
    overlap = quotient(len(a & b), len(a | b))
    return dict(content_title=content_title or None, title_token_jaccard=overlap,
                review=not content_title or overlap is None or overlap < 0.25)

def verify_record(row, doc):
    assert row["uuid"] == doc["uuid"], row["line"]
    paragraphs = doc["content"]["paragraphs"]
    selected = {(p["ordinal"],p["start"],p["end"]) for p in row["selected"]}
    for p in row["selected"]:
        original = paragraphs[p["ordinal"]]
        assert p["paragraph_idx"] == original.get("paragraph_idx")
        assert 0 <= p["start"] < p["end"] <= len(original["paragraph"])
    if row.get("error"):
        return
    for field in row["extraction"].values():
        assert (field["status"] == "yes") == bool(field["items"])
        for item in field["items"]:
            assert item["evidence"]
            for e in item["evidence"]:
                assert (e["ordinal"],e["start"],e["end"]) in selected
                original = paragraphs[e["ordinal"]]
                assert e["paragraph_idx"] == original.get("paragraph_idx")
                assert original["paragraph"][e["start"]:e["end"]] == e["text"]
            for c in item.get("citations", []):
                cid = c.get("id") or ""
                if (match := re.fullmatch(r"C(\d+)_(\d+)", cid)):
                    ord_, index = map(int, match.groups())
                    p = paragraphs[ord_]
                    src = p["cite"][index]
                    assert (src.get("text") or p["paragraph"][src["start"]:src["end"]]) == c["marker"]
                    assert src.get("ref_id") == c["ref_id"]
                    c_start, c_end = src["start"], src["end"]
                elif (match := re.fullmatch(r"I(\d+)_(\d+)", cid)):
                    ord_, _ = map(int, match.groups())
                    p = paragraphs[ord_]
                    c_start, c_end = c["start"], c["end"]
                    assert 0 <= c_start < c_end <= len(p["paragraph"])
                    assert p["paragraph"][c_start:c_end] == c["marker"]
                else:
                    raise AssertionError(f"Invalid citation id: {cid!r}")
                assert any(e["ordinal"] == ord_ and e["start"] <= c_start < c_end <= e["end"]
                           for e in item["evidence"])

def describe(records):
    if not records:
        return {}
    return dict(docs=len(records), valid=sum(not r.get("error") for r in records),
                truncated_input=sum(r["truncated_input"] for r in records),
                length_stop=sum(r["finish_reason"] == "length" for r in records),
                mean_input=statistics.mean(r["input_tokens"] for r in records),
                median_input=statistics.median(r["input_tokens"] for r in records),
                total_input=sum(r["input_tokens"] for r in records),
                total_output=sum(r["output_tokens"] for r in records),
                validations={key:sum(r.get("validation", {}).get(key, 0) for r in records)
                             for key in ("invalid_evidence", "invalid_citations", "orphaned_items")})

def read_outputs(paths):
    rows = {}
    for path in paths:
        for _, row in read_rows(path):
            assert row["line"] not in rows, row["line"]
            rows[row["line"]] = row
    return rows

def latex_tables(path, b, prod):
    def percentage(x):
        return "--" if x is None else f"{100*x:.1f}"
    def tab(cells):
        return " & ".join(map(str,cells)) + r" \\"
    lines = [r"\newcommand{\CorpusDocs}{"+str(prod["docs"])+"}",
             r"\newcommand{\ValidDocs}{"+str(prod["valid"])+"}",
             r"\newcommand{\ReviewDocs}{"+str(prod["metadata_review"])+"}",
             r"\newcommand{\BatchWall}{"+f'{prod["parallel_window_s"]:.1f}'+"}",
             r"\newcommand{\BatchRate}{"+f'{prod["parallel_docs_per_s"]:.2f}'+"}",
             r"\newcommand{\EvidenceAcc}{"+percentage(b["evidence"]["all"]["status_accuracy"])+r"\%}",
             r"\newcommand{\EvidenceFone}{"+percentage(b["evidence"]["all"]["item"]["f1"])+r"\%}",
             r"\newcommand{\QualityTable}{%"]
    names = ("摘要", "证据检索", "近全文")
    for name, mode in zip(names, MODES):
        m = b[mode]["all"]
        lines.append(tab([name, percentage(m["status_accuracy"]), percentage(m["joint_accuracy"]),
                          percentage(m["item"]["precision"]), percentage(m["item"]["recall"]),
                          percentage(m["item"]["f1"]), f'{m["reference_paragraphs_linked"]}/{m["gold_items"]}',
                          f'{m["cited_items"]}/{m["expected_citations"]}']))
    lines.extend(["}", r"\newcommand{\EfficiencyTable}{%"])
    for name, mode in zip(names, MODES):
        m = b[mode]
        c = m["runtime"]
        desc = m["output"]
        lines.append(tab([name, f'{desc["mean_input"]:.0f}', f'{desc["total_output"]:,}',
                          f'{c["run_s"]:.2f}', f'{desc["docs"]/c["run_s"]:.2f}',
                          f'{desc["valid"]}/{desc["docs"]}', desc["truncated_input"]]))
    lines.extend(["}", r"\newcommand{\FieldTable}{%"])
    for k, name in zip(CLASSES, ("新采", "已有", "模拟或计算", "AI")):
        f = b["evidence"]["all"]["by_field"][k]
        p = f["positive"]
        lines.append(tab([name, p["tp"]+p["fn"], percentage(f["status_accuracy"]), p["tp"], p["fp"], p["fn"], percentage(p["f1"])]))
    lines.extend(["}", r"\newcommand{\GroupTable}{%"])
    for name,mode in zip(names, MODES):
        x,y = b[mode]["random"],b[mode]["challenge"]
        lines.append(tab([name, percentage(x["status_accuracy"]), percentage(y["status_accuracy"]),
                          percentage(x["item"]["f1"]), percentage(y["item"]["f1"])]))
    lines.append("}")
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=pathlib.Path, required=True)
    ap.add_argument("--runs", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    args = ap.parse_args()
    gold = load_gold(args.output/"gold.tsv")
    summaries = {}
    details = {}
    production = read_outputs(sorted(args.runs.glob("evidence_*.jsonl")))
    docs = dict(read_rows(args.input))
    assert set(docs)==set(production)
    reviews = 0
    recovered_citations = 0
    dispositions = Counter()
    status_counts = {k: Counter() for k in CLASSES}
    with (args.output/"extraction.jsonl").open("w",encoding="utf-8") as out:
        for i,doc in docs.items():
            r = production[i]
            verify_record(r, doc)
            recovered_citations += recover_inline(r, doc)
            id_check = identify(doc)
            id_check["confirmed_conflict"] = i == 407
            if id_check["review"]:
                reviews += 1
            disposition = ("metadata_conflict" if id_check["confirmed_conflict"] else
                           "generation_error" if r.get("error") else
                           "metadata_review" if id_check["review"] else "extracted")
            dispositions[disposition] += 1
            # UUID is the source key. Declared DOI remains an unverified metadata value.
            result = dict(line=i, uuid=r["uuid"], title=r["title"], declared_doi=r["doi"],
                          disposition=disposition, identity_check=id_check, evidence_input=r["selected"],
                          extraction=None, validation=r.get("validation"), error=r.get("error"))
            if not r.get("error") and not id_check["confirmed_conflict"]:
                result["extraction"] = r["extraction"]
                for k, field in result["extraction"].items():
                    status_counts[k][field["status"]] += 1
                    for item in field["items"]:
                        for e in item["evidence"]:
                            e.pop("text", None)
            out.write(json.dumps(result,ensure_ascii=False)+"\n")
    for mode in MODES:
        p = args.runs/f"bench_{mode}.jsonl"
        rs = read_outputs([p])
        assert set(rs)==set(gold)
        answers = {}
        for i,r in rs.items():
            verify_record(r, docs[i])
            recover_inline(r, docs[i])
            if gold[i]["status"]["new"] != "excluded":
                answers[i]=score_doc(gold[i],r)
        details[mode] = answers
        sizes = describe(list(rs.values()))
        timing = json.loads(p.with_suffix(".metrics.json").read_text())
        summaries[mode] = dict(all=aggregate(list(answers.values())),
            random=aggregate([a for i,a in answers.items() if gold[i]["group"]=="random"]),
            challenge=aggregate([a for i,a in answers.items() if gold[i]["group"]=="challenge"]),
            output=sizes, runtime=timing)
    timings = [json.loads(p.read_text()) for p in sorted(args.runs.glob("evidence_*.metrics.json"))]
    assert sum(t["docs"] for t in timings)==len(docs)
    window = max(t["finished_unix"] for t in timings)-min(t["started_unix"] for t in timings)
    bulk = dict(**describe(list(production.values())), parallel_window_s=window,
                parallel_docs_per_s=len(production)/window, workers=timings,
                metadata_review=reviews, recovered_citations=recovered_citations, dispositions=dict(dispositions), statuses=status_counts)
    output = dict(input_sha256=hashlib.file_digest(args.input.open("rb"),"sha256").hexdigest(),
                  production=bulk, benchmark=summaries,
                  random_evidence_minus_abstract_ci=interval_delta(
                      {i:x for i,x in details["evidence"].items() if gold[i]["group"]=="random"},
                      {i:x for i,x in details["abstract"].items() if gold[i]["group"]=="random"}),
                  per_document=details)
    write_json(args.output/"evaluation.json",output)
    latex_tables(args.output/"report_numbers.tex",summaries,bulk)
    print(json.dumps(dict(prod=bulk["dispositions"], accuracy=[summaries[x]["all"]["status_accuracy"]
                                                              for x in MODES]), ensure_ascii=False))

if __name__ == "__main__":
    main()
