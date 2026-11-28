"""Utilitas bersama untuk semua halaman Streamlit (cache, loader, guard)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import clustering
from src.data import DATA_PATH, load_clean
from src.model_io import load_pipeline, models_ready


@st.cache_data(show_spinner="Memuat data...")
def load_data() -> pd.DataFrame:
    return load_clean()


def require_data() -> pd.DataFrame:
    """Ambil data bersih; jika CSV belum ada, tampilkan petunjuk lalu hentikan halaman."""
    try:
        return load_data()
    except FileNotFoundError:
        st.error("Dataset belum ditemukan.")
        st.markdown(
            f"Unduh **WA_Fn-UseC_-Telco-Customer-Churn.csv** dari "
            f"[Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data) "
            f"dan simpan di `{DATA_PATH.relative_to(ROOT)}`, lalu refresh halaman."
        )
        st.stop()


def require_models():
    """Pastikan model sudah dilatih; jika belum, latih otomatis sekali (beberapa menit)."""
    if not models_ready():
        with st.spinner("Model belum ada. Melatih semua model (sekitar 1-3 menit)..."):
            from src import train
            train.main()
        st.cache_resource.clear()


@st.cache_resource(show_spinner=False)
def get_pipeline(name: str):
    return load_pipeline(name)


@st.cache_data(show_spinner="Menghitung K optimal...")
def cached_sweep(df, method, k_max, seed, n_sample, gamma):
    return clustering.sweep_k(df, method, range(2, k_max + 1), seed, n_sample, gamma)


@st.cache_data(show_spinner="Menjalankan clustering...")
def cached_fit(df, method, k, seed, n_sample, gamma):
    return clustering.fit(df, method, k, seed, n_sample, gamma)


@st.cache_data(show_spinner="Membandingkan semua metode...")
def cached_compare(df, k, seed, n_sample):
    return clustering.compare_all(df, k, seed, n_sample)
