# Email Spam Detector (Transformers)

Fine-tunes **DistilBERT** to classify emails as **spam** or **ham** using
Hugging Face Transformers, with evaluation, a CLI and a Gradio web app.

## Project structure
```
email-spam-detector/
├── app.py               # Gradio web UI
├── requirements.txt
└── src/
    ├── config.py        # labels + hyper-parameters
    ├── preprocess.py    # HTML stripping / whitespace cleaning
    ├── data.py          # dataset loading (Enron emails, SMS, or your CSV)
    ├── train.py         # fine-tuning with Trainer API
    ├── evaluate.py      # classification report + confusion matrix
    └── predict.py       # SpamDetector class + CLI
```

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Train
```bash
# Real emails (Enron-Spam, ~33k) - GPU recommended
python -m src.train --dataset enron --epochs 3

# Small SMS dataset - fast on CPU
python -m src.train --dataset sms --epochs 2

# Quick smoke test (a few minutes on CPU)
python -m src.train --dataset sms --max_train_samples 500 --epochs 1

# Your own data: CSV with columns `text` and `label` (spam/ham or 1/0)
python -m src.train --dataset data/my_emails.csv
```
The best model is saved to `models/spam-distilbert/`.

## 2. Evaluate
```bash
python -m src.evaluate --dataset enron
```
Prints precision/recall/F1 and saves `confusion_matrix.png`.

## 3. Predict
```bash
python -m src.predict "You won a free iPhone! Click here now" --subject "Claim prize"
python -m src.predict --file email.txt
```

## 4. Web app
```bash
python app.py     # opens http://127.0.0.1:7860
```

## Use in code
```python
from src.predict import SpamDetector
det = SpamDetector("models/spam-distilbert")
print(det.predict("Lunch tomorrow at 1?"))
```

## Notes & ideas
- Swap the model with `--model_name roberta-base` or `bert-base-uncased`.
- Raise `--max_length 512` for long emails (slower).
- Lower the `threshold` in `SpamDetector` to catch more spam (more false
  positives); raise it to be safer with legitimate mail.
- Next steps: parse `.eml` files, add a FastAPI endpoint, export to ONNX.

---

# Deploying as a website

The web version is a **FastAPI** server (`api/main.py`) that loads the model
once and serves both the UI (`web/index.html`) and a JSON API.

```
POST /api/predict   {"subject": "...", "body": "..."}
GET  /api/health
GET  /docs          (interactive Swagger docs)
```

## Run locally
```bash
pip install -r requirements-web.txt
uvicorn api.main:app --port 8000        # open http://localhost:8000
```

## Option A: Hugging Face Spaces (free, recommended)
1. Push your trained model to the Hub (`huggingface-cli login`, then
   `huggingface-cli upload <you>/spam-distilbert models/spam-distilbert`).
2. Create a new **Space** with the **Docker** SDK.
3. Upload `src/`, `api/`, `web/`, `requirements-web.txt` and the Dockerfile
   (remove the `COPY models` line).
4. In Space settings add a variable `MODEL_DIR = <you>/spam-distilbert`.
   The Space serves on port 7860, which the Dockerfile already uses.

## Option B: Render / Railway / Fly.io
Push the repo to GitHub, create a **Web Service** from the Dockerfile
(include `models/spam-distilbert` in the repo using Git LFS, or set
`MODEL_DIR` to your Hub model id). The `PORT` variable is read automatically.

## Option C: Any VPS
```bash
docker build -t mail-inspector .
docker run -p 80:7860 mail-inspector
```
