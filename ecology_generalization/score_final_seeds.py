"""Score the three frozen final samples after a candidate passes full verification."""
import argparse
import json
from pathlib import Path

from score_groups import base, digest, score_runs


SEEDS = (11, 42, 999)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample_ids(manifest):
    return {line for group in manifest["groups"].values() for line in group}


def verify(args):
    full = load_json(args.full_report)
    if not full["passes_full_checks"] or full["sha256"] != digest(args.input):
        raise ValueError("The full-corpus report must pass for the same input corpus")
    settings = full["settings"]
    dev_ids = set().union(*(sample_ids(load_json(p)) for p in args.work.glob("dev_manifest_*.json")))
    if not dev_ids:
        raise ValueError("Development manifests are unavailable for the overlap check")
    seen = set()
    results = {}
    for seed in SEEDS:
        manifest_path = args.work / f"final_manifest_{seed}.json"
        manifest = load_json(manifest_path)
        ids = sample_ids(manifest)
        if manifest["stage"] != "final" or manifest["seed"] != seed or ids & dev_ids:
            raise ValueError(f"Invalid held-out manifest for seed {seed}")
        seen.update(ids)
        outputs = args.runs / f"final_{seed}"
        for group in manifest["groups"]:
            stats = load_json(outputs / f"{group}.metrics.json")
            for field in ("algorithm", "model", "max_context", "max_output", "evidence_chars",
                          "gpu_memory_utilization", "tensor_parallel", "compact_json", "positional_items", "mtp_draft_tokens",
                          "max_batched_tokens", "retry_length_stops", "mamba_ssm_cache_dtype", "require_item_evidence",
                          "suffix_draft_tokens", "compact_policy"):
                if stats.get(field) != settings.get(field):
                    raise ValueError(f"Final seed {seed}, {group} differs from the full run in {field}")
        gold = args.work / f"gold_final_{seed}.tsv"
        result = score_runs(args.input, manifest_path, gold, [outputs])
        metrics = result["algorithms"][settings["algorithm"]]
        result["accuracy_at_least_95_percent"] = metrics["accuracy_mean"] >= .95
        result["sample_std_at_most_2_percentage_points"] = metrics["accuracy_sample_std"] <= .02
        results[seed] = result
    return dict(algorithm=settings["algorithm"], model=settings["model"], input_sha256=full["sha256"],
                full_seconds=full["batch_seconds"], reference_seconds=full["reference_seconds"],
                draws=300, unique_documents=len(seen), seeds=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="Manifests and held-out reference labels")
    parser.add_argument("--runs", type=Path, required=True, help="Directory containing final_11, final_42 and final_999")
    parser.add_argument("--full-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args)
    temporary = args.output.with_suffix(".partial")
    base.write_json(temporary, result)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
