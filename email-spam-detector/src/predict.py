"""Inference helper + CLI.

    python -m src.predict "Congratulations! You won a $1000 gift card. Click now"
    python -m src.predict --file email.txt
"""
import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .preprocess import clean_email


class SpamDetector:
    def __init__(self, model_dir: str = "models/spam-distilbert",
                 max_length: int = 256, threshold: float = 0.5):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir).to(self.device).eval()
        self.max_length = max_length
        self.threshold = threshold

    @torch.inference_mode()
    def predict(self, text: str, subject: str | None = None) -> dict:
        return self.predict_batch([text], [subject])[0]

    @torch.inference_mode()
    def predict_batch(self, texts, subjects=None) -> list[dict]:
        subjects = subjects or [None] * len(texts)
        cleaned = [clean_email(t, s) for t, s in zip(texts, subjects)]
        enc = self.tok(cleaned, truncation=True, max_length=self.max_length,
                       padding=True, return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu()
        out = []
        for p in probs:
            spam_p = float(p[1])
            out.append({"label": "spam" if spam_p >= self.threshold else "ham",
                        "spam_probability": spam_p,
                        "ham_probability": float(p[0])})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="Email text")
    ap.add_argument("--file", help="Read email body from a text file")
    ap.add_argument("--subject", default=None)
    ap.add_argument("--model_dir", default="models/spam-distilbert")
    a = ap.parse_args()

    if a.file:
        with open(a.file, encoding="utf-8", errors="ignore") as f:
            text = f.read()
    elif a.text:
        text = a.text
    else:
        ap.error("Provide email text or --file")

    r = SpamDetector(a.model_dir).predict(text, a.subject)
    print(f"Prediction : {r['label'].upper()}")
    print(f"Spam prob. : {r['spam_probability']:.2%}")


if __name__ == "__main__":
    main()
