"""Central configuration for the spam detector project."""
from dataclasses import dataclass

LABELS = ["ham", "spam"]
ID2LABEL = {0: "ham", 1: "spam"}
LABEL2ID = {"ham": 0, "spam": 1}


@dataclass
class TrainConfig:
    model_name: str = "distilbert-base-uncased"
    dataset: str = "enron"          # enron | sms | path/to/file.csv
    output_dir: str = "models/spam-distilbert"
    max_length: int = 256
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    val_size: float = 0.1
    seed: int = 42
    max_train_samples: int | None = None   # use a small number for quick CPU tests
