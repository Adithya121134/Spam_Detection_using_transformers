"""Fine-tune a Transformer (DistilBERT by default) for spam classification.

Example:
    python -m src.train --dataset enron --epochs 3
    python -m src.train --dataset sms --max_train_samples 500   # quick test
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments, set_seed)

from .config import ID2LABEL, LABEL2ID, TrainConfig
from .data import load_spam_dataset


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0)
    return {"accuracy": accuracy_score(labels, preds),
            "precision": p, "recall": r, "f1": f1}


def parse_args() -> TrainConfig:
    d = TrainConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default=d.model_name)
    ap.add_argument("--dataset", default=d.dataset)
    ap.add_argument("--output_dir", default=d.output_dir)
    ap.add_argument("--max_length", type=int, default=d.max_length)
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch_size", type=int, default=d.batch_size)
    ap.add_argument("--learning_rate", type=float, default=d.learning_rate)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=d.seed)
    return TrainConfig(**vars(ap.parse_args()))


def main():
    cfg = parse_args()
    set_seed(cfg.seed)

    ds = load_spam_dataset(cfg.dataset, cfg.val_size, cfg.seed)
    if cfg.max_train_samples:
        ds["train"] = ds["train"].shuffle(seed=cfg.seed).select(
            range(min(cfg.max_train_samples, len(ds["train"]))))
    print({k: len(v) for k, v in ds.items()})

    tok = AutoTokenizer.from_pretrained(cfg.model_name)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=cfg.max_length)

    tokenized = ds.map(tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)

    args = TrainingArguments(
        output_dir=os.path.join(cfg.output_dir, "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size * 2,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=2,
        logging_steps=50,
        seed=cfg.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    test_metrics = trainer.evaluate(tokenized["test"], metric_key_prefix="test")
    print("TEST:", test_metrics)

    trainer.save_model(cfg.output_dir)
    tok.save_pretrained(cfg.output_dir)
    with open(os.path.join(cfg.output_dir, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"Model saved to {cfg.output_dir}")


if __name__ == "__main__":
    main()
