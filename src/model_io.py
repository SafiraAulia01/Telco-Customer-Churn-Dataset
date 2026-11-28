"""Helper baca/tulis artefak model (dipakai training & dashboard)."""
from __future__ import annotations

import json
import re

import joblib
import pandas as pd

from .data import MODEL_DIR

PIPE_DIR = MODEL_DIR / "pipelines"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def models_ready() -> bool:
    return (MODEL_DIR / "meta.json").exists() and PIPE_DIR.exists() and any(PIPE_DIR.glob("*.joblib"))


def load_json(name: str):
    with open(MODEL_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_meta() -> dict:
    return load_json("meta.json")


def load_metrics() -> pd.DataFrame:
    return pd.read_csv(MODEL_DIR / "metrics.csv")


def load_importance() -> pd.DataFrame:
    return pd.read_csv(MODEL_DIR / "feature_importance.csv")


def load_pipeline(name: str):
    return joblib.load(PIPE_DIR / f"{slug(name)}.joblib")
