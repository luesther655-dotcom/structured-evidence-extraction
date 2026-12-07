"""Reuse existing references and append manually reviewed articles for one development round."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

from score_groups import CLASSES, base, digest, read_reference

ROOT = Path(__file__).resolve().parent
HEADER = ("line", "status", *CLASSES)


def read_rows(path, header=True):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, fieldnames=None if header else HEADER, delimiter="\t")
        for row in reader:
            yield int(row["line"]), row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--fresh", type=Path, help="TSV without a header, containing only newly annotated articles")
    args = parser.parse_args()

    manifest = json.loads((ROOT / f"dev_manifest_{args.round:02d}.json").read_text(encoding="utf-8"))
    ids = {i for batch in manifest["groups"].values() for i in batch}
    source = ROOT.parent / "date_ecology_v3(1).jsonl"
    if digest(source) != manifest["input_sha256"]:
        raise ValueError("Corpus hash does not match the frozen sample")
    docs = {i: d for i, d in base.read_rows(source) if i in ids}
    if {str(i): d["uuid"] for i, d in docs.items()} != manifest["uuids"]:
        raise ValueError("Corpus UUIDs do not match the frozen sample")

    previous = {}
    for number in range(1, args.round):
        for i, row in read_rows(ROOT / f"gold_dev{number:02d}.tsv"):
            if i in previous and row["status"] != previous[i]["status"]:
                raise ValueError(f"Conflicting references at article {i}")
            previous.setdefault(i, row)
    provided = {}
    for i, row in read_rows(args.fresh, header=False) if args.fresh else ():
        if i in provided:
            raise ValueError(f"Duplicate new reference at article {i}")
        provided[i] = row
    missing = ids - previous.keys()
    if set(provided) != missing:
        raise ValueError(f"Missing references: {sorted(missing - provided.keys())}; unexpected: {sorted(provided.keys() - missing)}")

    merged = previous | provided
    destination = ROOT / f"gold_dev{args.round:02d}.tsv"
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory() as scratch:
        pending = Path(scratch) / destination.name
        with pending.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=HEADER, delimiter="\t")
            writer.writeheader()
            writer.writerows(merged[i] for i in sorted(ids))
        read_reference(pending, docs)
        with destination.open("xb") as stream:
            stream.write(pending.read_bytes())
    print(f"Verified {len(ids)} references: {len(ids) - len(provided)} reused, {len(provided)} new.")


if __name__ == "__main__":
    main()
