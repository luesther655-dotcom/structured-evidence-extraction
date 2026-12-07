"""Verify the extraction shards and compare their four-GPU wall window with the released run."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from score_groups import CLASSES, base, digest


GPU_COUNT = 4
DOCUMENTS = 1000
WORKER_SETTINGS = (
    "algorithm", "model", "mode", "tensor_parallel", "max_context", "max_output",
    "batch_size", "max_concurrent_sequences", "gpu_memory_utilization", "prefix_cache", "eager",
)


def verify(input_path, runs, baseline_path):
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    corpus_hash = digest(input_path)
    if corpus_hash != baseline["sha256"]:
        raise ValueError("The candidate corpus differs from the released baseline corpus")
    reference_seconds = baseline["batch_seconds"]
    if not math.isfinite(reference_seconds) or reference_seconds <= 0:
        raise ValueError("The released baseline has an invalid timing window")

    workers = []
    rows = {}
    first = json.loads((runs / "evidence_0.metrics.json").read_text(encoding="utf-8"))
    shards, tensor_parallel = first["shards"], first["tensor_parallel"]
    if (type(shards) is not int or type(tensor_parallel) is not int or shards < 1 or
            tensor_parallel < 1 or shards * tensor_parallel != GPU_COUNT):
        raise ValueError("The extraction layout must use four GPUs")
    for shard in range(shards):
        output_path = runs / f"evidence_{shard}.jsonl"
        metrics_path = output_path.with_suffix(".metrics.json")
        stats = json.loads(metrics_path.read_text(encoding="utf-8"))
        batch = base.read_outputs([output_path])
        expected = set(range(shard + 1, DOCUMENTS + 1, shards))
        if (stats["shard"] != shard or stats["shards"] != shards or stats["docs"] != len(expected)
                or expected != set(batch)):
            raise ValueError(f"Shard {shard} has mismatched metrics or document IDs")
        start, end, run_s = stats["started_unix"], stats["finished_unix"], stats["run_s"]
        if (not all(math.isfinite(x) for x in (start, end, run_s)) or end <= start or run_s <= 0
                or not math.isclose(end - start, run_s, rel_tol=0, abs_tol=0.05)):
            raise ValueError(f"Shard {shard} has inconsistent worker timing")
        workers.append(stats)
        rows.update(batch)

    settings = {key: workers[0][key] for key in WORKER_SETTINGS}
    settings.update({key: workers[0].get(key) for key in (
        "compact_json", "positional_items", "evidence_chars", "mtp_draft_tokens", "max_batched_tokens", "retry_length_stops",
        "mamba_ssm_cache_dtype", "require_item_evidence", "suffix_draft_tokens", "compact_policy",
    )})
    if settings["mode"] != "evidence":
        raise ValueError("The comparison requires evidence extraction")
    if any(worker.get(key) != value for worker in workers[1:] for key, value in settings.items()):
        raise ValueError("Worker settings differ across shards")

    checked = 0
    body_issues = Counter()
    for number, document in base.read_rows(input_path):
        if number not in rows:
            raise ValueError(f"Missing full-run output for corpus line {number}")
        row = rows[number]
        paragraphs = document["content"]["paragraphs"]
        if row["variant"] != "evidence" or any(not 0 <= e["ordinal"] < len(paragraphs) for e in row["selected"]):
            raise ValueError(f"Invalid evidence selection at corpus line {number}")
        base.verify_record(row, document)
        if not row.get("error"):
            if set(row["extraction"]) != set(CLASSES):
                raise ValueError(f"Missing or unexpected extraction fields at corpus line {number}")
            if any(field["status"] not in ("yes", "no", "unclear") for field in row["extraction"].values()):
                raise ValueError(f"Invalid extraction status at corpus line {number}")
        if row.get("body_issue"):
            body_issues[row["body_issue"]] += 1
        checked += 1
    if checked != DOCUMENTS:
        raise ValueError(f"Expected {DOCUMENTS} corpus documents, found {checked}")

    seconds = max(w["finished_unix"] for w in workers) - min(w["started_unix"] for w in workers)
    summary = base.describe(list(rows.values()))
    return dict(
        sha256=corpus_hash, settings=settings, summary=summary, body_issues=body_issues, gpu_count=GPU_COUNT,
        batch_seconds=seconds, reference_seconds=reference_seconds, throughput=checked / seconds,
        time_at_most_reference=seconds <= reference_seconds,
        all_outputs_valid=summary["valid"] == checked,
        passes_full_checks=seconds <= reference_seconds and summary["valid"] == checked,
        workers=workers,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.input, args.runs, args.baseline)
    temporary = args.output.with_suffix(".partial")
    base.write_json(temporary, report)
    temporary.replace(args.output)
    print(f"{report['summary']['valid']}/{DOCUMENTS} valid; {report['batch_seconds']:.6f} seconds; "
          f"reference {report['reference_seconds']:.6f}; passes {report['passes_full_checks']}")


if __name__ == "__main__":
    main()
