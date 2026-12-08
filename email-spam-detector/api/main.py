"""FastAPI service: serves the web UI and a JSON prediction API.

Run locally:  uvicorn api.main:app --reload --port 8000
MODEL_DIR can be a local folder or a Hugging Face Hub model id.
"""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predict import SpamDetector

MODEL_DIR = os.getenv("MODEL_DIR", "models/spam-distilbert")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["detector"] = SpamDetector(MODEL_DIR)   # load once at startup
    yield
    state.clear()


app = FastAPI(title="Mail Inspector API", version="1.0.0", lifespan=lifespan)


class EmailIn(BaseModel):
    subject: str | None = Field(default=None, max_length=300)
    body: str = Field(min_length=1, max_length=20000)


class PredictionOut(BaseModel):
    label: str
    spam_probability: float
    ham_probability: float
    latency_ms: float


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_DIR, "loaded": "detector" in state}


@app.post("/api/predict", response_model=PredictionOut)
def predict(email: EmailIn):
    if not email.body.strip():
        raise HTTPException(422, "Email body is empty.")
    t0 = time.perf_counter()
    result = state["detector"].predict(email.body, email.subject)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return result


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
