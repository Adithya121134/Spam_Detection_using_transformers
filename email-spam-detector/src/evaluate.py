"""Evaluate a trained model on the test split: report + confusion matrix.

    python -m src.evaluate --dataset enron --model_dir models/spam-distilbert
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from .config import LABELS
from .data import load_spam_dataset
from .predict import SpamDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="enron")
    ap.add_argument("--model_dir", default="models/spam-distilbert")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_samples", type=int, default=None)
    a = ap.parse_args()

    test = load_spam_dataset(a.dataset)["test"]
    if a.max_samples:
        test = test.select(range(min(a.max_samples, len(test))))
    det = SpamDetector(a.model_dir)

    preds = []
    texts = test["text"]
    for i in range(0, len(texts), a.batch_size):
        res = det.predict_batch(texts[i:i + a.batch_size])
        preds += [LABELS.index(r["label"]) for r in res]

    y = np.array(test["label"])
    print(classification_report(y, preds, target_names=LABELS, digits=4))
    cm = confusion_matrix(y, preds)
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues")
    plt.title("Spam detector - confusion matrix")
    plt.savefig(f"{a.model_dir}/confusion_matrix.png", dpi=150, bbox_inches="tight")
    print(f"Saved {a.model_dir}/confusion_matrix.png")


if __name__ == "__main__":
    main()
