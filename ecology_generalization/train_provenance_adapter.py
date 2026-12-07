"""Train a four-field article classifier from development references."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "ecology_iteration").is_dir():
    sys.path.insert(0, str(ROOT / "ecology_iteration"))
import replay
import provenance_decision

FIELDS = ("new", "prior", "computed", "ai")
STATES = ("n", "y", "u")
TASK = (
    "Read the title and excerpts for this single scientific article. "
    "Determine whether the current authors acquired original empirical observations, "
    "used earlier data or specimens, used or produced substantive computed data, "
    "or applied an AI method. Distinguish direct study actions from background mentions."
)


def read_labels(gold, reserved):
    labels = {}
    excluded = set()
    for path in reserved:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        excluded.update(i for group in manifest["groups"].values() for i in group)
    for path in gold:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                article = int(row["line"])
                targets = tuple(STATES.index(status) for status in row["status"])
                if len(targets) != len(FIELDS):
                    raise ValueError(f"Invalid label at article {article}")
                if article in excluded or (article in labels and targets != labels[article]):
                    raise ValueError(f"Reserved or conflicting article {article}")
                labels[article] = targets
    return labels


def features(record, line, tokenizer, limit):
    base = replay.base
    meta = base.get_metadata(line, record)
    selected = provenance_decision.select(replay, base.index_paper(record), "evidence")
    evidence = "\n".join(replay.render_lean(excerpt) for excerpt in selected)
    messages = [
        {"role": "system", "content": TASK},
        {"role": "user", "content": f"Title: {meta['title']}\n{evidence}"},
    ]
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        truncation=True, max_length=limit, return_dict=False,
    )
    return {"input_ids": ids}


class ArticleDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


class ProvenanceTrainer(Trainer):
    def __init__(self, *, weights, **kwargs):
        super().__init__(**kwargs)
        self.weights = weights
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.float().reshape(-1, len(FIELDS), len(STATES))
        losses = functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        weights = self.weights.to(logits.device).gather(1, labels.T).T
        loss = (losses * weights).sum() / weights.sum()
        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gold", type=Path, nargs="+", required=True)
    parser.add_argument("--reserved", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--length", type=int, default=3072)
    args = parser.parse_args()

    labels = read_labels(args.gold, args.reserved)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    examples = []
    for line, record in replay.base.read_rows(args.input):
        if line in labels:
            example = features(record, line, tokenizer, args.length)
            examples.append(dict(example, labels=labels[line]))
    if len(examples) != len(labels):
        raise ValueError("Corpus and development labels have different articles")
    def collate(rows):
        padded = tokenizer.pad([{"input_ids": row["input_ids"]} for row in rows],
                               return_tensors="pt", pad_to_multiple_of=8)
        padded["labels"] = torch.tensor([row["labels"] for row in rows], dtype=torch.long)
        return padded

    weights = []
    for states in zip(*labels.values(), strict=True):
        counts = Counter(states)
        largest = max(counts.values())
        weights.append([min(3.0, (largest / max(1, counts[i])) ** 0.3) for i in range(len(STATES))])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(FIELDS) * len(STATES), torch_dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa",
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
    )
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    enable_inputs = getattr(model, "enable_input_require_grads", None)
    if enable_inputs is not None:
        enable_inputs()
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Training on {len(examples)} different articles.", flush=True)
        model.print_trainable_parameters()
    settings = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, learning_rate=2e-4,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True, optim="adamw_torch_fused", warmup_ratio=0.08,
        logging_steps=5, save_strategy="epoch", save_total_limit=2,
        dataloader_num_workers=0, ddp_find_unused_parameters=False,
        report_to=[], remove_unused_columns=False, seed=1201,
    )
    trainer = ProvenanceTrainer(
        weights=torch.tensor(weights, dtype=torch.float32), model=model, args=settings,
        train_dataset=ArticleDataset(examples), data_collator=collate,
    )
    trainer.train()
    trainer.save_model(str(args.output / "final"))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output / "final")


if __name__ == "__main__":
    main()
