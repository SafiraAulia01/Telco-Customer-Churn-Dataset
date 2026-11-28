import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]  # root repo diprioritaskan

import plotly.express as px
import streamlit as st

from src.app_utils import cached_compare, cached_fit, cached_sweep, require_data
from src.clustering import CLUSTER_CAT, CLUSTER_NUM, METHODS

st.set_page_config(page_title="Clustering", page_icon="🧩", layout="wide")
st.title("🧩 Segmentasi Pelanggan (Clustering)")
df = require_data()

THEORY = {
    "K-Means": r"""
**Pusat klaster = rata-rata (mean)**, jarak Euclidean. Meminimalkan
$J=\sum_{i=1}^{K}\sum_{x_j\in C_i}\|x_j-\mu_i\|^2$ (*inertia/WCSS*).
1. Tentukan K → 2. inisialisasi centroid (k-means++) → 3. assign ke centroid terdekat → 4. update centroid = mean → 5. ulangi sampai konvergen.
Cepat, tetapi **sensitif terhadap outlier**. Data: numerik.""",
    "K-Medoids": r"""
**Pusat klaster = medoid** (titik data asli dengan total jarak terkecil ke anggotanya). Meminimalkan total jarak
$C=\sum_i\sum_{P\in C_i}|P-C_i|$. Lebih **robust terhadap outlier**, tetapi lebih lambat
(matriks jarak $O(n^2)$) — karena itu dashboard memakai **sampel acak** (atur di bawah). Jarak: Manhattan.""",
    "K-Medians": r"""
**Pusat klaster = median per fitur**, jarak **Manhattan**: $d(x,y)=\sum_k|x_k-y_k|$.
Tahan outlier; pusat bisa berupa titik yang tidak ada di data (beda dengan medoid).
Contoh materi: 6 titik, K=2 → median akhir (2,2) dan (9,8) (diverifikasi di `tests/`).""",
    "K-Modes": r"""
Untuk **data kategorik**. Jarak = *simple matching* (jumlah atribut yang berbeda), pusat klaster = **modus** tiap atribut.
Biaya (*cost*) = total ketidakcocokan titik dengan modus klasternya. Dipakai di sini pada 16 atribut kategorik
(tanpa `Churn` agar bisa dipakai untuk profiling).""",
    "K-Prototypes": r"""
**Hibrida** K-Means (numerik) + K-Modes (kategorik):
$d(x,q)=\sum_{j}(x_j-q_j)^2+\gamma\sum_j\delta(x_j,q_j)$.
$\gamma$ menyeimbangkan bobot komponen numerik vs kategorik (kosongkan = otomatis dari kmodes).
Cocok untuk data campuran seperti Telco (3 numerik + 16 kategorik).""",
}


def render(method: str):
    kind = METHODS[method]["kind"]
    feats = {"numeric": CLUSTER_NUM, "categorical": CLUSTER_CAT, "mixed": CLUSTER_NUM + CLUSTER_CAT}[kind]
    with st.expander("📘 Konsep & algoritma", expanded=False):
        st.markdown(THEORY[method])
        st.caption("Fitur yang dipakai: " + ", ".join(feats))

    c1, c2, c3, c4 = st.columns(4)
    k = c1.slider("Jumlah klaster (K)", 2, 8, 3, key=f"k_{method}")
    seed = int(c2.number_input("Random state", 0, 9999, 42, key=f"seed_{method}"))
    n_sample = int(c3.number_input("Ukuran sampel (K-Medoids)", 500, 4000, 2000, 250, key=f"n_{method}",
                                   disabled=method != "K-Medoids"))
    gamma = None
    if method == "K-Prototypes":
        g = c4.number_input("Gamma (0 = otomatis)", 0.0, 10.0, 0.0, 0.1, key=f"g_{method}")
        gamma = g if g > 0 else None

    slow = kind != "numeric"
    if st.checkbox("Tampilkan grafik pemilihan K (Elbow / Silhouette)", value=not slow, key=f"sw_{method}",
                   help="Untuk K-Modes/K-Prototypes proses ini lebih lama."):
        kmax = 6 if slow else 8
        sw = cached_sweep(df, method, kmax, seed, n_sample, gamma)
        a, b = st.columns(2)
        a.plotly_chart(px.line(sw, x="K", y="Cost", markers=True, title="Elbow (cost vs K)"))
        if sw["Silhouette"].notna().any():
            b.plotly_chart(px.line(sw, x="K", y="Silhouette", markers=True, title="Silhouette vs K (makin tinggi makin baik)"))
            st.caption(f"K terbaik menurut silhouette: **{int(sw.loc[sw['Silhouette'].idxmax(), 'K'])}**")
        else:
            b.info("Silhouette berbasis jarak numerik, tidak dihitung untuk metode dengan fitur kategorik. Gunakan Elbow pada cost.")

    r = cached_fit(df, method, k, seed, n_sample, gamma)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Data dipakai", f"{len(r['df']):,}")
    m2.metric("Cost", f"{r['cost']:,.1f}")
    m3.metric("Silhouette", "—" if r["silhouette"] != r["silhouette"] else f"{r['silhouette']:.3f}")
    m4.metric("Waktu", f"{r['seconds']} dtk")

    plot = r["df"].copy()
    plot["Cluster"] = r["labels"].astype(str)
    plot["PC1"], plot["PC2"] = r["proj"][:, 0], r["proj"][:, 1]
    a, b = st.columns([3, 2])
    a.plotly_chart(px.scatter(plot, x="PC1", y="PC2", color="Cluster", opacity=0.6,
                              hover_data=["tenure", "MonthlyCharges", "Contract"],
                              title=f"{method} (K={k}) — proyeksi PCA 2D"))
    prof = r["profile"].reset_index()
    prof["Cluster"] = prof["Cluster"].astype(str)
    b.plotly_chart(px.bar(prof, x="Cluster", y="Churn rate (%)", color="Cluster", text_auto=".1f",
                          title="Churn rate per klaster"))

    st.subheader("Profil klaster")
    st.dataframe(r["profile"])
    if r["centers"] is not None:
        st.caption("Pusat klaster" + (" (satuan asli)" if kind != "categorical" else " (modus)"))
        st.dataframe(r["centers"])
    st.download_button("⬇️ Unduh hasil klaster (CSV)",
                       plot.drop(columns=["PC1", "PC2"]).to_csv(index=False).encode("utf-8"),
                       f"cluster_{method.lower().replace('-', '')}_k{k}.csv", "text/csv", key=f"dl_{method}")


tabs = st.tabs(list(METHODS) + ["⚖️ Perbandingan"])
for t, m in zip(tabs[:-1], METHODS):
    with t:
        render(m)

with tabs[-1]:
    st.markdown("Jalankan **semua metode** dengan K yang sama. Catatan: *cost* tidak bisa dibandingkan antar metode "
                "(satuannya berbeda); bandingkan **silhouette** (numerik) dan **seberapa jauh churn rate antar klaster berbeda**.")
    k = st.slider("K", 2, 6, 3, key="k_cmp")
    if st.button("▶️ Jalankan perbandingan", type="primary"):
        st.dataframe(cached_compare(df, k, 42, 2000))
