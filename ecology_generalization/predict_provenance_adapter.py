"""Run status-only inference of the trained adapter on five frozen sample groups."""
import argparse
import json
from pathlib import Path
import time

from peft import PeftModel
import torch

from train_provenance_adapter import (
    AutoModelForSequenceClassification, AutoTokenizer, FIELDS, STATES, features, replay,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--length", type=int, default=3072)
    args = parser.parse_args()
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True)
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(FIELDS) * len(STATES), torch_dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa", pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
    )
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).eval().to("cuda")
    torch.cuda.synchronize()
    setup = time.perf_counter() - started

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    groups = manifest["groups"]
    requested = {i for group in groups.values() for i in group}
    if len(groups) != 5 or len(requested) != 100 or any(len(g) != 20 for g in groups.values()):
        raise ValueError("Expected five disjoint groups of 20")
    docs = {i: record for i, record in replay.base.read_rows(args.input) if i in requested}
    if {str(i): record["uuid"] for i, record in docs.items()} != manifest["uuids"]:
        raise ValueError("Corpus does not match the UUIDs in the frozen groups")
    results = {}
    with torch.inference_mode():
        for name, ids in groups.items():
            rows = []
            started = time.perf_counter()
            for start in range(0, len(ids), args.batch):
                batch = ids[start:start + args.batch]
                prompts = [features(docs[i], i, tokenizer, args.length) for i in batch]
                encoded = tokenizer.pad(prompts, return_tensors="pt", pad_to_multiple_of=8).to("cuda")
                logits = model(**encoded).logits.float().reshape(-1, len(FIELDS), len(STATES))
                probs = logits.softmax(dim=-1).cpu()
                for i, probabilities in zip(batch, probs.tolist(), strict=True):
                    status = {
                        field: STATES[max(range(len(STATES)), key=row.__getitem__)]
                        for field, row in zip(FIELDS, probabilities, strict=True)
                    }
                    rows.append({"line": i, "status": status, "probabilities": probabilities})
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            results[name] = {"seconds": elapsed, "rows": rows}
            print(f"{name}: {len(rows)} documents, {elapsed:.2f} seconds", flush=True)
    payload = {
        "model": Path(args.model).name, "adapter": str(args.adapter),
        "manifest_seed": manifest["seed"], "input_sha256": manifest["input_sha256"],
        "setup_seconds": setup, "groups": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
