"""Dataset loading. Returns a DatasetDict with train / validation / test splits
and two columns: `text` (str) and `label` (0 = ham, 1 = spam)."""
import os

from datasets import ClassLabel, DatasetDict, load_dataset

from .config import LABELS
from .preprocess import clean_email

_STR_LABELS = {"ham": 0, "legit": 0, "not spam": 0, "0": 0,
               "spam": 1, "phishing": 1, "1": 1}


def _normalise(ds):
    """Make sure we have `text` + ClassLabel `label` columns, cleaned text."""
    if "text" not in ds.column_names:
        for alt in ("sms", "email", "message", "body", "Message"):
            if alt in ds.column_names:
                ds = ds.rename_column(alt, "text")
                break
    if "label" not in ds.column_names:
        for alt in ("Category", "label_text", "spam", "class", "target"):
            if alt in ds.column_names:
                ds = ds.rename_column(alt, "label")
                break

    def fix(ex):
        lab = ex["label"]
        if isinstance(lab, str):
            lab = _STR_LABELS[lab.strip().lower()]
        return {"text": clean_email(str(ex["text"])), "label": int(lab)}

    ds = ds.map(fix, remove_columns=[c for c in ds.column_names])
    ds = ds.filter(lambda ex: len(ex["text"]) > 0)
    return ds.cast_column("label", ClassLabel(names=LABELS))


def load_spam_dataset(name: str = "enron", val_size: float = 0.1,
                      seed: int = 42) -> DatasetDict:
    if name == "enron":
        raw = load_dataset("SetFit/enron_spam")           # real emails, ~33k
        train = _normalise(raw["train"])
        test = _normalise(raw["test"])
    elif name == "sms":
        raw = load_dataset("ucirvine/sms_spam")["train"]  # SMS, ~5.5k
        full = _normalise(raw).train_test_split(
            test_size=0.15, seed=seed, stratify_by_column="label")
        train, test = full["train"], full["test"]
    elif os.path.isfile(name):                            # custom CSV
        raw = load_dataset("csv", data_files=name)["train"]
        full = _normalise(raw).train_test_split(
            test_size=0.15, seed=seed, stratify_by_column="label")
        train, test = full["train"], full["test"]
    else:
        raise ValueError(f"Unknown dataset '{name}'. Use enron | sms | path.csv")

    split = train.train_test_split(test_size=val_size, seed=seed,
                                   stratify_by_column="label")
    return DatasetDict(train=split["train"], validation=split["test"], test=test)
