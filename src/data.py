
"""Pemuatan, pembersihan, dan feature engineering dataset Telco Customer Churn."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"

TARGET = "Churn"
ID_COL = "customerID"

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

CAT_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

EXPECTED_COLS = [
    ID_COL,
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    TARGET,
]


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Membaca CSV dan memvalidasi struktur dataset."""

    path = Path(path) if path else DATA_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}.\n"
            "Simpan file CSV Telco Customer Churn di folder data/."
        )

    # Dataset standar menggunakan delimiter koma.
    df = pd.read_csv(path, sep=",", encoding="utf-8-sig")

    # Rapikan nama kolom.
    df.columns = df.columns.astype(str).str.strip()

    # Jika hanya terbaca satu kolom, coba deteksi delimiter alternatif.
    if len(df.columns) == 1:
        df = pd.read_csv(
            path,
            sep=None,
            engine="python",
            encoding="utf-8-sig"
        )
        df.columns = df.columns.astype(str).str.strip()

    # Validasi struktur dataset.
    missing = [c for c in EXPECTED_COLS if c not in df.columns]

    if missing:
        raise ValueError(
            "Struktur dataset tidak sesuai.\n"
            f"Jumlah kolom terdeteksi: {len(df.columns)}\n"
            f"Kolom yang tidak ditemukan: {missing}\n"
            f"Kolom yang terbaca: {df.columns.tolist()}"
        )

    # Gunakan hanya kolom dataset yang diperlukan.
    df = df[EXPECTED_COLS].copy()

    return df


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalisasi tipe data untuk training maupun inference."""

    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    # Pastikan kolom numerik benar-benar numerik.
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Rapikan kolom kategorikal.
    for col in CAT_COLS:
        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
        )

        df[col] = df[col].replace({
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA
        })

    # Ubah SeniorCitizen menjadi kategori.
    df["SeniorCitizen"] = (
        df["SeniorCitizen"]
        .map({
            "0": "No",
            "1": "Yes",
            "No": "No",
            "Yes": "Yes"
        })
        .astype("string")
    )

    # Tangani TotalCharges yang kosong.
    missing_total = df["TotalCharges"].isna()

    # Jangan mengisi dengan estimasi tagihan karena nilai aktual
    # tidak selalu sama dengan MonthlyCharges x tenure.
    # Nilai kosong dibiarkan agar ditangani oleh preprocessing model.

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data untuk analisis dan pemodelan."""

    df = _normalize(df)

    # Hapus data tanpa target atau tenure.
    df = df.dropna(subset=[TARGET, "tenure"])

    # Hapus 11 pelanggan baru dengan tenure = 0.
    df = df[df["tenure"] > 0]

    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Membuat fitur jumlah layanan tambahan."""

    df = df.copy()

    for col in ADDON_COLS:
        if col not in df.columns:
            df[col] = "No"

    df["NumAddons"] = (
        df[ADDON_COLS]
        .eq("Yes")
        .sum(axis=1)
    )

    return df


def load_clean(path: str | Path | None = None) -> pd.DataFrame:
    """Memuat data bersih beserta fitur turunan."""

    return add_features(
        clean(
            load_raw(path)
        )
    ).reset_index(drop=True)


def get_xy(df: pd.DataFrame):
    """Memisahkan fitur X dan target biner y."""

    X = df.drop(
        columns=[ID_COL, TARGET],
        errors="ignore"
    )

    y = (df[TARGET] == "Yes").astype(int)

    return X, y


def prepare_inference(df: pd.DataFrame) -> pd.DataFrame:
    """Menyiapkan data baru untuk prediksi."""

    return add_features(
        _normalize(df)
    )
