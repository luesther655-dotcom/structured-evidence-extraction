"""Validate a single source-reviewed label set and project it onto the three seeds."""
import argparse
import csv
import io
import json
from pathlib import Path

from score_final_seeds import SEEDS, sample_ids
from score_groups import CLASSES, FLAGS, base, digest, read_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()
    corpus_sha = digest(args.input)
    manifests = {}
    for seed in SEEDS:
        path = args.work / f"final_manifest_{seed}.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        groups = manifest["groups"]
        if (manifest["input_sha256"] != corpus_sha or manifest["stage"] != "final" or manifest["seed"] != seed
                or len(groups) != 5 or any(len(ids) != 20 for ids in groups.values()) or len(sample_ids(manifest)) != 100):
            raise ValueError(f"Invalid final manifest for seed {seed}")
        manifests[seed] = manifest
    union = set().union(*(sample_ids(m) for m in manifests.values()))
    docs = {i: d for i, d in base.read_rows(args.input) if i in union}
    for seed, manifest in manifests.items():
        if {str(i): docs[i]["uuid"] for i in sample_ids(manifest)} != manifest["uuids"]:
            raise ValueError(f"Corpus UUIDs differ from final manifest {seed}")
    reviewed = read_reference(args.labels, docs)

    letters = {status: flag for flag, status in FLAGS.items()}
    rendered = {}
    for seed, manifest in manifests.items():
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
        writer.writerow(("line", "status", *CLASSES))
        for i in sorted(sample_ids(manifest)):
            rows = [reviewed[i][field] for field in CLASSES]
            writer.writerow((i, "".join(letters[s] for s, _ in rows),
                             *( ",".join(str(a) for a in sorted(anchors)) for _, anchors in rows)))
        destination = args.work / f"gold_final_{seed}.tsv"
        rendered[destination] = buffer.getvalue()
    for path, text in rendered.items():
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Existing labels differ from validated references: {path}")
    for path, text in rendered.items():
        if not path.exists():
            path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Verified {len(reviewed)} unique references and projected 100 labels for each of {SEEDS}.")


if __name__ == "__main__":
    main()
