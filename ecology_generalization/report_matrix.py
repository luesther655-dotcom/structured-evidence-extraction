"""Freeze, run, and score the matched model comparisons for the rewritten report."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

from freeze_samples import FINAL_SEEDS, make_groups
from score_groups import CLASSES, base as scorer, digest, read_reference, score_runs


ABLATIONS = {"full": None, "no_product": "product", "no_source": "source", "no_window": "window"}
MODELS = ("qwen3", "qwen36", "qwen38")
CHECKPOINTS = {
    "qwen3": "Qwen3-30B-A3B-FP8",
    "qwen36": "Qwen3.6-35B-A3B-FP8",
    "qwen38": "Qwen3.8-27B-FP8",
}
CORPUS = "date_ecology_v3(1).jsonl"
VARIANT = "activity_guarded_windows"
CONTEXT, MAX_OUTPUT, SEQUENCES, GPU_FRACTION = 5120, 1100, 20, .90


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def ids(groups):
    return {i for g in groups.values() for i in g}


def freeze(input_path, reference, work):
    corpus_hash = digest(input_path)
    docs = dict(scorer.read_rows(input_path))
    reserved = set().union(*(ids(read_json(reference / f"final_manifest_{s}.json")["groups"]) for s in FINAL_SEEDS))
    labels = {}
    for source in sorted(reference.glob("gold_dev[0-9][0-9].tsv")):
        with source.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                line = int(row["line"])
                if line in labels and labels[line]["status"] != row["status"]:
                    raise ValueError(f"Conflicting status references for {line}")
                labels.setdefault(line, row)
    pool = sorted(labels.keys() - reserved)
    tune = read_json(reference / "dev_manifest_19.json")
    if tune["input_sha256"] != corpus_hash or not ids(tune["groups"]) <= set(pool):
        raise ValueError("Incompatible reference corpus or ablation samples")
    seed_pool = sorted(set(pool) - ids(tune["groups"]))
    groups = {"ablation": tune["groups"], **{f"seed_{s}": make_groups(seed_pool, s) for s in FINAL_SEEDS}}
    pn = dict(ablations=ABLATIONS, seeds=list(FINAL_SEEDS), seed_pool_size=len(seed_pool),
              input_sha256=corpus_hash, seed_unique_docs=len(set.union(*(ids(groups[f"seed_{s}"]) for s in FINAL_SEEDS))))
    work.mkdir(parents=True, exist_ok=True)
    for name, samples in groups.items():
        lines = ids(samples)
        document_ids = {str(i): docs[i]["uuid"] for i in sorted(lines)}
        seed = tune["seed"] if name == "ablation" else int(name.removeprefix("seed_"))
        write_json(work / f"{name}.json", dict(stage="report_development", seed=seed, groups=samples,
                   input_sha256=corpus_hash, uuids=document_ids))
        label_path = work / f"{name}.tsv"
        with label_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("line", "status", *CLASSES), delimiter="\t")
            writer.writeheader()
            writer.writerows(labels[i] for i in sorted(lines))
        read_reference(label_path, {i: docs[i] for i in lines})
    write_json(work / "protocol.json", pn)
    print(f"100 ablation articles, {len(seed_pool)} reference articles eligible for seeded evaluation, "
          f"{pn['seed_unique_docs']} distinct articles across three seeds.", flush=True)


def layout(part):
    if part == "ablation":
        return [(name, "ablation", dropped) for name, dropped in ABLATIONS.items()]
    if part == "seeds":
        return [(f"seed_{seed}", f"seed_{seed}", None) for seed in FINAL_SEEDS]
    return layout("ablation") + layout("seeds")


def run(input_path, work, model_key, model_path, part, variant=VARIANT):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from run_groups import article_integrity, configure_variant, replay

    if Path(model_path).name != CHECKPOINTS[model_key]:
        raise ValueError(f"Unexpected checkpoint for {model_key}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    def tokenize(messages, **kwargs):
        return tokenizer.apply_chat_template(messages, return_dict=False, **kwargs)

    token_interface = SimpleNamespace(apply_chat_template=tokenize)
    started = time.perf_counter()
    model = LLM(model=model_path, dtype="bfloat16", max_model_len=CONTEXT, max_num_seqs=SEQUENCES,
                tensor_parallel_size=1, gpu_memory_utilization=GPU_FRACTION, enable_prefix_caching=True,
                limit_mm_per_prompt={"image": 0, "video": 0}, seed=1130,
                structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True})
    init_seconds = time.perf_counter() - started
    base = replay.base
    generate = partial(article_integrity.extract_checked, fields=base.CLASSES, retry_length_stops=True)
    config = dict(mode="evidence", compare=False, benchmark=True, smoke=False, limit=None,
                  context=CONTEXT, max_output=MAX_OUTPUT, gpu_fraction=GPU_FRACTION,
                  tensor_parallel=1, eager=False, batch=20, model=model_path, input=input_path, shard=0, shards=1)
    for name, manifest, dropped in layout(part):
        directory = work / model_key / name
        directory.mkdir(parents=True, exist_ok=True)
        sample = read_json(work / f"{manifest}.json")
        if sample["input_sha256"] != digest(input_path) or len(ids(sample["groups"])) != 100:
            raise ValueError(f"Invalid sample {manifest}")
        schema = configure_variant(variant, ablation=dropped)
        params = SamplingParams(temperature=0, max_tokens=MAX_OUTPUT,
                                structured_outputs=StructuredOutputsParams(json=schema))
        if not model.reset_prefix_cache():
            raise RuntimeError("Prefix cache did not reset at the start of the comparison")
        for group, group_ids in sample["groups"].items():
            destination = directory / f"{group}.jsonl"
            if destination.exists():
                raise FileExistsError(destination)
            base.BENCHMARK_IDS = group_ids
            print(f"{model_key} {name} {group}", flush=True)
            base.run_variant(argparse.Namespace(**config, output=destination), token_interface, model, params,
                             init_seconds, generate_batch=generate, assess_document=article_integrity.classify)
            metrics = destination.with_suffix(".metrics.json")
            stats = read_json(metrics)
            stats.update(algorithm=name, implementation=variant, ablation=dropped, model_key=model_key,
                         prefix_cache=True, compact_json=True, speculative=False, max_concurrent_sequences=SEQUENCES)
            write_json(metrics, stats)


def score(input_path, work, variant=VARIANT):
    protocol = read_json(work / "protocol.json")
    if protocol["input_sha256"] != digest(input_path):
        raise ValueError("Reference and measured corpora differ")
    output = {"protocol": protocol, "implementation": variant, "models": {}}
    for model_key in MODELS:
        results = {}
        for name, sample, dropped in layout("all"):
            directory = work / model_key / name
            for group in read_json(work / f"{sample}.json")["groups"]:
                stats = read_json(directory / f"{group}.metrics.json")
                conditions = (stats["docs"] == 20, stats["implementation"] == variant,
                              stats["ablation"] == dropped, stats["model"] == CHECKPOINTS[model_key],
                              stats["model_key"] == model_key, stats["algorithm"] == name,
                              stats["max_context"] == CONTEXT, stats["max_output"] == MAX_OUTPUT,
                              stats["max_concurrent_sequences"] == SEQUENCES, stats["speculative"] is False,
                              stats["gpu_memory_utilization"] == GPU_FRACTION, stats["tensor_parallel"] == 1,
                              stats["prefix_cache"] is True, stats["compact_json"] is True)
                if not all(conditions):
                    raise ValueError(f"Protocol mismatch in {model_key}/{name}/{group}")
            result = score_runs(input_path, work / f"{sample}.json", work / f"{sample}.tsv", [directory])
            metric = result["algorithms"][name]
            results[name] = {key: metric[key] for key in ("accuracy_mean", "accuracy_sample_std", "sum_seconds", "group")}
        results["seed_mean"] = {key: statistics.mean(results[f"seed_{s}"][key] for s in FINAL_SEEDS)
                                for key in ("accuracy_mean", "sum_seconds")}
        output["models"][model_key] = results
    write_json(work / "report_results.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "score"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model-key", choices=MODELS)
    parser.add_argument("--model")
    parser.add_argument("--part", choices=("all", "ablation", "seeds"), default="all")
    parser.add_argument("--variant", default=VARIANT)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.input, args.reference, args.work)
    elif args.mode == "run":
        if not args.model_key or not args.model:
            parser.error("run requires --model-key and --model")
        run(args.input, args.work, args.model_key, args.model, args.part, variant=args.variant)
    else:
        score(args.input, args.work, variant=args.variant)


if __name__ == "__main__":
    main()
