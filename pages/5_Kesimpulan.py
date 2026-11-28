import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]  # root repo diprioritaskan

import pandas as pd
import streamlit as st

from src.app_utils import require_data
from src.data import TARGET
from src.model_io import load_importance, load_meta, load_metrics, models_ready

st.set_page_config(page_title="Kesimpulan", page_icon="✅", layout="wide")
st.title("✅ Kesimpulan & Rekomendasi")
df = require_data()
churn = df[TARGET] == "Yes"
rate = lambda col: df.groupby(col)[TARGET].apply(lambda s: (s == "Yes").mean() * 100).round(1)

st.subheader("1. Temuan utama (dihitung langsung dari data)")
a, b, c = st.columns(3)
a.markdown("**Contract**"); a.dataframe(rate("Contract").rename("Churn %"))
b.markdown("**InternetService**"); b.dataframe(rate("InternetService").rename("Churn %"))
c.markdown("**PaymentMethod**"); c.dataframe(rate("PaymentMethod").rename("Churn %"))
t = pd.cut(df.tenure, [0, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
st.markdown("**Kelompok tenure (bulan)**")
st.dataframe(df.groupby(t, observed=True)[TARGET].apply(lambda s: (s == "Yes").mean() * 100).round(1).rename("Churn %").to_frame().T)

st.markdown(f"""
- Churn rate keseluruhan **{churn.mean()*100:.1f}%** → data tidak seimbang, jadi evaluasi memakai Recall/F1/ROC-AUC, bukan hanya accuracy.
- Kontrak **month-to-month**, pelanggan **baru**, pembayaran **electronic check**, dan layanan **fiber optic** dikaitkan dengan churn lebih tinggi.
- Pelanggan **tanpa Online Security / Tech Support** lebih sering churn; kontrak panjang dan tenure lama menekan churn.
- Gender hampir tidak berpengaruh.
""")

if models_ready():
    meta, metrics, imp = load_meta(), load_metrics(), load_importance()
    st.subheader("2. Model prediksi")
    st.markdown(f"""
- Model terbaik (CV ROC-AUC): **{meta['best_model']}**, ROC-AUC test **{meta['metrics_at_best_threshold']['ROC-AUC']:.3f}**.
- Dengan threshold optimal **{meta['best_threshold']}**: recall **{meta['metrics_at_best_threshold']['Recall']:.2f}**, precision **{meta['metrics_at_best_threshold']['Precision']:.2f}**.
- Fitur paling berpengaruh: **{', '.join(imp['Fitur'].head(5))}**.
- Menurunkan threshold dari 0.5 menaikkan recall (lebih banyak churner tertangkap) dengan biaya lebih banyak false alarm — pilih sesuai biaya kampanye retensi.
""")

st.subheader("3. Rekomendasi bisnis")
st.markdown("""
1. **Konversi kontrak** — insentif pindah dari month-to-month ke 1/2 tahun.
2. **Program onboarding** 0–12 bulan pertama (periode churn paling tinggi).
3. **Bundling Tech Support & Online Security**, terutama untuk pelanggan fiber optic.
4. **Pembayaran otomatis** — diskon kecil untuk pindah dari electronic check.
5. **Targeting** — gunakan skor model + segmen clustering untuk memprioritaskan kampanye retensi pada klaster dengan churn rate tertinggi.
""")
st.caption("Gunakan halaman Clustering untuk melihat profil tiap segmen dan bandingkan dengan temuan di atas.")
