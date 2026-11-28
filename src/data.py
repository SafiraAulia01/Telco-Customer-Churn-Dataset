"""Pemuatan, pembersihan, dan feature engineering dataset Telco Customer Churn.

Dataset : https://www.kaggle.com/datasets/blastchar/telco-customer-churn
File    : data/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"

TARGET = "Churn"
ID_COL = "customerID"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Baca CSV mentah."""
    path = Path(path) if path else DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}.\n"
            "Unduh dari Kaggle (blastchar/telco-customer-churn) lalu simpan di folder data/."
        )
    return pd.read_csv(path)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Rapikan tipe data (dipakai untuk training maupun inference)."""
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip()

    # TotalCharges di CSV berisi 11 string kosong ' ' -> NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    miss = df["TotalCharges"].isna()
    df.loc[miss, "TotalCharges"] = df.loc[miss, "MonthlyCharges"] * df.loc[miss, "tenure"]

    # SeniorCitizen 0/1 -> No/Yes agar konsisten sebagai kategori
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Pembersihan data training.

    11 baris dengan tenure == 0 adalah pelanggan baru yang belum punya tagihan
    (TotalCharges kosong, semuanya Churn = No) -> dihapus.
    """
    df = _normalize(df)
    return df[df["tenure"] > 0].reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering: jumlah layanan tambahan yang diambil pelanggan."""
    df = df.copy()
    df["NumAddons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    return df


def load_clean(path: str | Path | None = None) -> pd.DataFrame:
    """Data bersih + fitur turunan, siap untuk EDA / modeling / clustering."""
    return add_features(clean(load_raw(path))).reset_index(drop=True)


def get_xy(df: pd.DataFrame):
    """Pisahkan fitur (X) dan target biner (y: 1 = Churn)."""
    X = df.drop(columns=[ID_COL, TARGET], errors="ignore")
    y = (df[TARGET] == "Yes").astype(int)
    return X, y


def prepare_inference(df: pd.DataFrame) -> pd.DataFrame:
    """Siapkan data baru (tanpa menghapus baris) untuk diprediksi."""
    return add_features(_normalize(df))
