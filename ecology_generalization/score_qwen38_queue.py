"""Verify and score the frozen development sets as Qwen3.8 runs complete."""
import argparse
import json
from pathlib import Path
import time

from score_groups import base, score_runs


RUNS = {
    11: ("fp8_watch", {"qwen38_fp8": "qwen38_27b_fp8"}),
    12: ("pair_watch", {"qwen38_direct": "qwen38_direct", "qwen38_reuse_audit": "qwen38_reuse_audit"}),
    13: ("pair_watch", {"qwen38_direct": "qwen38_direct", "qwen38_product": "qwen38_product_evidence"}),
    14: ("pair_watch", {"qwen38_direct": "qwen38_direct", "qwen38_items": "qwen38_compact_items"}),
}


def complete_run(run, groups, algorithm):
    for group in groups:
        if not (run / f"{group}.jsonl").is_file():
            return False
        try:
            stats = json.loads((run / f"{group}.metrics.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return False
        if stats.get("algorithm") != algorithm or stats.get("docs") != 20:
            return False
    return True


def supervisor_running(pid_file):
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        stat = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    return stat.rpartition(") ")[2].split()[0] not in {"Z", "X"}


def score_round(input_path, work, tag, run_dirs):
    return score_runs(input_path, work / f"dev_manifest_{tag}.json", work / f"gold_dev{tag}.tsv",
                      [work / f"dev{tag}_{run}" for run in run_dirs])


def add_development_checks(result):
    baseline = result["algorithms"]["integrity_current"]
    checks = {}
    for name, metrics in result["algorithms"].items():
        if name == "integrity_current":
            continue
        conditions = {
            "accuracy_at_least_95_percent": metrics["accuracy_mean"] >= 0.95,
            "sample_std_at_most_2_percentage_points": metrics["accuracy_sample_std"] <= 0.02,
            "time_no_more_than_paired_baseline": metrics["sum_seconds"] <= baseline["sum_seconds"],
        }
        checks[name] = dict(conditions, passes_development_checks=all(conditions.values()))
    result["development_checks"] = checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check-baselines", action="store_true")
    args = parser.parse_args()
    if args.check_baselines:
        for number in RUNS:
            print(f"Round {number} baseline", flush=True)
            score_round(args.input, args.work, f"{number:02d}", ["integrity_current_3"])
        return

    pending = set(RUNS)
    deadline = time.monotonic() + 16 * 3600
    failed = False
    while pending and time.monotonic() < deadline:
        for number in sorted(pending):
            tag = f"{number:02d}"
            watch_suffix, run_algorithms = RUNS[number]
            manifest = json.loads((args.work / f"dev_manifest_{tag}.json").read_text(encoding="utf-8"))
            groups = manifest["groups"]
            if all(complete_run(args.work / f"dev{tag}_{run}", groups, algorithm)
                   for run, algorithm in run_algorithms.items()):
                print(f"Verifying round {number}", flush=True)
                result = score_round(args.input, args.work, tag, ["integrity_current_3", *run_algorithms])
                add_development_checks(result)
                output = args.work / f"dev{tag}_qwen38_results.json"
                temporary = output.with_suffix(".partial")
                base.write_json(temporary, result)
                temporary.replace(output)
                print(f"Verified round {number}: {output.name}", flush=True)
                pending.remove(number)
            elif not supervisor_running(args.work / f"dev{tag}_qwen38_{watch_suffix}.pid"):
                print(f"Round {number} supervisor ended before every group became ready.", flush=True)
                pending.remove(number)
                failed = True
        if pending:
            time.sleep(20)
    if pending:
        print(f"Timed out with pending rounds: {sorted(pending)}", flush=True)
    if pending or failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
