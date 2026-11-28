import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]  # root repo diprioritaskan

"""Halaman utama dashboard Telco Customer Churn.  Jalankan: streamlit run app.py"""
import streamlit as st

from src.app_utils import require_data
from src.data import ADDON_COLS, TARGET

st.set_page_config(page_title="Telco Churn Dashboard", page_icon="📡", layout="wide")

df = require_data()

st.title("📡 Telco Customer Churn — Analisis, Prediksi & Segmentasi")
st.caption("Dataset IBM Telco Customer Churn (Kaggle: blastchar/telco-customer-churn). "
           "Gunakan menu di sidebar kiri untuk berpindah halaman.")

churn = (df[TARGET] == "Yes")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Jumlah pelanggan", f"{len(df):,}")
c2.metric("Churn rate", f"{churn.mean()*100:.1f}%")
c3.metric("Rata-rata tenure", f"{df['tenure'].mean():.1f} bln")
c4.metric("Rata-rata tagihan/bln", f"${df['MonthlyCharges'].mean():.2f}")
c5.metric("Pendapatan bulanan berisiko", f"${df.loc[churn, 'MonthlyCharges'].sum():,.0f}",
          help="Jumlah MonthlyCharges pelanggan yang churn")

st.divider()
left, right = st.columns([3, 2])
with left:
    st.subheader("Isi dashboard")
    st.markdown(
        """
| Halaman | Isi |
|---|---|
| **1 · EDA** | Distribusi churn, perbandingan kategori/numerik, korelasi, filter interaktif |
| **2 · Evaluasi Model** | Perbandingan 12+ algoritma, ROC, confusion matrix, fitur terpenting |
| **3 · Prediksi Pelanggan** | Form prediksi satu pelanggan + prediksi massal via upload CSV |
| **4 · Clustering** | K-Means, K-Medoids, K-Medians, K-Modes, K-Prototypes + profil segmen |
| **5 · Kesimpulan** | Ringkasan temuan & rekomendasi bisnis |
"""
    )
with right:
    st.subheader("Alur analisis")
    st.markdown(
        """
1. **Cleaning** — `TotalCharges` diubah ke numerik; 11 baris `tenure = 0` dibuang
2. **Feature engineering** — `NumAddons` (jumlah layanan tambahan)
3. **Prediksi** — pipeline `StandardScaler + One-Hot + model`, split stratified 80/20, CV 5-fold
4. **Segmentasi** — 5 algoritma clustering untuk profil pelanggan
"""
    )

with st.expander("📖 Kamus data"):
    st.markdown(
        f"""
- **tenure** — lama berlangganan (bulan) · **MonthlyCharges / TotalCharges** — tagihan bulanan / total
- **Contract** — Month-to-month, One year, Two year · **PaymentMethod** — metode pembayaran
- **InternetService** — DSL, Fiber optic, No · **{', '.join(ADDON_COLS)}** — layanan tambahan
- **SeniorCitizen, Partner, Dependents, gender** — demografi · **PaperlessBilling** — tagihan digital
- **NumAddons** *(fitur buatan)* — jumlah layanan tambahan berstatus *Yes*
- **Churn** — target: pelanggan berhenti dalam sebulan terakhir
"""
    )

with st.expander("🔎 Pratinjau data bersih"):
    st.dataframe(df.head(100))
