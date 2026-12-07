"""Score classification-only outputs without treating them as extraction runs."""
import argparse
import json
from pathlib import Path
import statistics

from cross_validate_provenance import measure
from score_groups import CLASSES, FLAGS, base, digest, read_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    groups = manifest["groups"]
    requested = {i for ids in groups.values() for i in ids}
    if len(groups) != 5 or any(len(ids) != 20 for ids in groups.values()) or len(requested) != 100:
        raise ValueError("Expected five disjoint groups of 20")
    if digest(args.input) != manifest["input_sha256"]:
        raise ValueError("Corpus hash does not match manifest")
    docs = {i: doc for i, doc in base.read_rows(args.input) if i in requested}
    if {str(i): doc["uuid"] for i, doc in docs.items()} != manifest["uuids"]:
        raise ValueError("Corpus UUIDs do not match manifest")
    references = read_reference(args.gold, docs)
    expected = {i: [references[i][k][0] for k in CLASSES] for i in requested}

    repetitions = {}
    for path in args.predictions:
        source = json.loads(path.read_text(encoding="utf-8"))
        if source["manifest_seed"] != manifest["seed"] or source["input_sha256"] != manifest["input_sha256"]:
            raise ValueError(f"Input mismatch in {path}")
        if set(source["groups"]) != set(groups):
            raise ValueError(f"Group mismatch in {path}")
        states, timings = {}, {}
        for name, ids in groups.items():
            batch = source["groups"][name]
            if [row["line"] for row in batch["rows"]] != ids:
                raise ValueError(f"Document order mismatch in {path}, {name}")
            timings[name] = batch["seconds"]
            for row in batch["rows"]:
                states[row["line"]] = [FLAGS[row["status"][field]] for field in CLASSES]
        score = measure(groups, expected, states)
        score.update(model=source["model"], predictions=states, seconds=timings,
                     setup_seconds=source["setup_seconds"])
        repetitions[path.name] = score
    group_accuracy = {
        name: statistics.mean(score["group_accuracy"][name] for score in repetitions.values())
        for name in groups
    }
    accuracy = list(group_accuracy.values())
    summary = dict(
        group_accuracy=group_accuracy, accuracy_mean=statistics.mean(accuracy),
        accuracy_sample_std=statistics.stdev(accuracy),
        sum_seconds=statistics.mean(sum(score["seconds"].values()) for score in repetitions.values()),
    )
    print(json.dumps(summary, ensure_ascii=False))
    base.write_json(args.output, dict(
        seed=manifest["seed"], input_sha256=manifest["input_sha256"], reference_sha256=digest(args.gold),
        measurement="status_only", summary=summary, repetitions=repetitions,
    ))


if __name__ == "__main__":
    main()
