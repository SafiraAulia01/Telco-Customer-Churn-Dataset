
"""
Exploratory Data Analysis - Telco Customer Churn
Analisis distribusi pelanggan, karakteristik churn,
variabel kategorikal, numerik, dan korelasi.
"""

# ============================================================
# 1. IMPORT LIBRARY
# ============================================================

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app_utils import require_data
from src.data import ID_COL, TARGET, NUM_COLS, CAT_COLS


# ============================================================
# 2. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Exploratory Data Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Exploratory Data Analysis")
st.markdown(
    """
    Halaman ini menyajikan eksplorasi data pelanggan Telco Customer Churn
    untuk memahami karakteristik pelanggan dan faktor yang berhubungan
    dengan keputusan pelanggan untuk berhenti berlangganan.
    """
)

st.divider()


# ============================================================
# 3. MEMUAT DATA
# ============================================================

try:
    df = require_data().copy()

except Exception as e:
    st.error(f"Gagal memuat dataset: {e}")
    st.stop()


# Membersihkan nama kolom
df.columns = df.columns.astype(str).str.strip()

# Memastikan kolom target tersedia
if TARGET not in df.columns:
    st.error(f"Kolom target '{TARGET}' tidak ditemukan.")
    st.stop()

# Memastikan variabel wajib tersedia
required_cols = [
    ID_COL,
    TARGET,
    "tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService"
]

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    st.error(
        f"Kolom berikut tidak ditemukan: {missing_cols}"
    )
    st.write("Kolom yang tersedia:", df.columns.tolist())
    st.stop()


# ============================================================
# 4. VALIDASI DAN TIPE DATA
# ============================================================

df["tenure"] = pd.to_numeric(
    df["tenure"],
    errors="coerce"
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"],
    errors="coerce"
)

for col in NUM_COLS:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

df = df.dropna(
    subset=["tenure", "MonthlyCharges", TARGET]
).copy()

if df.empty:
    st.error("Dataset tidak memiliki data yang dapat dianalisis.")
    st.stop()


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

addon_cols = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

available_addons = [
    col for col in addon_cols
    if col in df.columns
]

if "NumAddons" not in df.columns:

    if available_addons:
        df["NumAddons"] = (
            df[available_addons]
            .eq("Yes")
            .sum(axis=1)
        )
    else:
        df["NumAddons"] = 0


# ============================================================
# 6. FILTER DATA
# ============================================================

st.sidebar.header("🔎 Filter Data")

contract_options = sorted(
    df["Contract"].dropna().unique().tolist()
)

internet_options = sorted(
    df["InternetService"].dropna().unique().tolist()
)

f_contract = st.sidebar.multiselect(
    "Jenis Kontrak",
    options=contract_options,
    default=contract_options
)

f_internet = st.sidebar.multiselect(
    "Jenis Layanan Internet",
    options=internet_options,
    default=internet_options
)

min_tenure = int(df["tenure"].min())
max_tenure = int(df["tenure"].max())

f_tenure = st.sidebar.slider(
    "Tenure (bulan)",
    min_value=min_tenure,
    max_value=max_tenure,
    value=(min_tenure, max_tenure)
)

# Terapkan filter
d = df[
    df["Contract"].isin(f_contract)
    & df["InternetService"].isin(f_internet)
    & df["tenure"].between(
        f_tenure[0],
        f_tenure[1]
    )
].copy()

if d.empty:
    st.warning(
        "Tidak terdapat pelanggan yang sesuai dengan filter yang dipilih."
    )
    st.stop()


# ============================================================
# 7. KELOMPOK TENURE
# ============================================================

d["TenureGroup"] = pd.cut(
    d["tenure"],
    bins=[-1, 12, 24, 48, float("inf")],
    labels=[
        "0-12 bulan",
        "13-24 bulan",
        "25-48 bulan",
        "Lebih dari 48 bulan"
    ]
)


# ============================================================
# 8. IDENTIFIKASI VARIABEL
# ============================================================

# Variabel kategorikal berdasarkan data dictionary
cat_cols = [
    col for col in CAT_COLS
    if col in d.columns
    and col not in [ID_COL, TARGET]
]

# Variabel numerik
num_cols = [
    col for col in NUM_COLS + ["NumAddons"]
    if col in d.columns
    and pd.api.types.is_numeric_dtype(d[col])
]

# Pemeriksaan
if not cat_cols:
    st.error(
        "Variabel kategorikal tidak ditemukan. "
        "Periksa hasil pembacaan CSV pada src/data.py."
    )
    st.write("Kolom dataset:", d.columns.tolist())
    st.stop()

if not num_cols:
    st.error("Variabel numerik tidak ditemukan.")
    st.stop()


# ============================================================
# 9. RINGKASAN DATA
# ============================================================

st.subheader("Ringkasan Data Pelanggan")

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Jumlah Pelanggan",
    f"{len(d):,}"
)

k2.metric(
    "Churn Rate",
    f"{(d[TARGET] == 'Yes').mean() * 100:.2f}%"
)

k3.metric(
    "Rata-rata Tenure",
    f"{d['tenure'].mean():.1f} bulan"
)

k4.metric(
    "Rata-rata Tagihan",
    f"${d['MonthlyCharges'].mean():.2f}"
)

st.caption(
    f"Data setelah filter: {len(d):,} pelanggan "
    f"dari total {len(df):,} pelanggan."
)

st.divider()


# ============================================================
# 10. TAB ANALISIS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Distribusi Churn",
    "Kategorikal vs Churn",
    "Numerik vs Churn",
    "Korelasi",
    "Ringkasan Data"
])


# ============================================================
# TAB 1: DISTRIBUSI CHURN
# ============================================================

with tab1:

    st.subheader("Distribusi Status Churn")

    col1, col2 = st.columns(2)

    churn_count = (
        d[TARGET]
        .value_counts()
        .rename_axis("Status Churn")
        .reset_index(name="Jumlah Pelanggan")
    )

    colors = {
        "No": "#4C78A8",
        "Yes": "#E4572E"
    }

    with col1:

        fig = px.pie(
            churn_count,
            names="Status Churn",
            values="Jumlah Pelanggan",
            hole=0.45,
            color="Status Churn",
            color_discrete_map=colors,
            title="Proporsi Pelanggan Churn dan Tidak Churn"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        churn_tenure = (
            d.groupby(
                "TenureGroup",
                observed=True
            )[TARGET]
            .apply(
                lambda x: (x == "Yes").mean() * 100
            )
            .reset_index(name="Churn Rate (%)")
        )

        fig = px.bar(
            churn_tenure,
            x="TenureGroup",
            y="Churn Rate (%)",
            text_auto=".2f",
            title="Churn Rate Berdasarkan Kelompok Tenure"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown(
        """
        **Interpretasi:**

        Grafik pertama menunjukkan perbandingan jumlah pelanggan
        yang berhenti dan masih menggunakan layanan.

        Grafik kedua menunjukkan persentase churn pada setiap
        kelompok lama berlangganan.
        """
    )


# ============================================================
# TAB 2: KATEGORIKAL VS CHURN
# ============================================================

with tab2:

    st.subheader(
        "Analisis Variabel Kategorikal terhadap Churn"
    )

    selected_cat = st.selectbox(
        "Pilih variabel kategorikal",
        options=cat_cols,
        index=(
            cat_cols.index("Contract")
            if "Contract" in cat_cols
            else 0
        )
    )

    col1, col2 = st.columns(2)

    # Menghitung churn rate setiap kategori
    category_rate = (
        d.groupby(
            selected_cat,
            observed=True
        )[TARGET]
        .apply(
            lambda x: (x == "Yes").mean() * 100
        )
        .reset_index(name="Churn Rate (%)")
    )

    with col1:

        fig = px.bar(
            category_rate.sort_values(
                "Churn Rate (%)"
            ),
            x="Churn Rate (%)",
            y=selected_cat,
            orientation="h",
            text_auto=".2f",
            title=f"Churn Rate Berdasarkan {selected_cat}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Menghitung jumlah pelanggan
    category_count = (
        d.groupby(
            [selected_cat, TARGET],
            observed=True
        )
        .size()
        .reset_index(name="Jumlah Pelanggan")
    )

    with col2:

        fig = px.bar(
            category_count,
            x=selected_cat,
            y="Jumlah Pelanggan",
            color=TARGET,
            barmode="group",
            color_discrete_map=colors,
            title=f"Jumlah Pelanggan Berdasarkan {selected_cat}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown(
        f"""
        **Interpretasi:**

        Analisis ini membandingkan persentase churn dan jumlah
        pelanggan pada setiap kategori variabel **{selected_cat}**.
        """
    )

    st.dataframe(
        category_rate.sort_values(
            "Churn Rate (%)",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# TAB 3: NUMERIK VS CHURN
# ============================================================

with tab3:

    st.subheader(
        "Analisis Variabel Numerik terhadap Churn"
    )

    selected_num = st.selectbox(
        "Pilih variabel numerik",
        options=num_cols,
        index=0
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            d,
            x=selected_num,
            color=TARGET,
            nbins=40,
            barmode="overlay",
            opacity=0.65,
            color_discrete_map=colors,
            title=f"Distribusi {selected_num}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.box(
            d,
            x=TARGET,
            y=selected_num,
            color=TARGET,
            color_discrete_map=colors,
            title=f"{selected_num} Berdasarkan Status Churn"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown(
        """
        **Interpretasi:**

        Histogram digunakan untuk melihat distribusi nilai variabel
        numerik pada masing-masing kelompok churn.

        Boxplot digunakan untuk membandingkan median, sebaran,
        dan kemungkinan pencilan antara pelanggan churn dan
        tidak churn.
        """
    )

    st.subheader("Statistik Deskriptif")

    descriptive = (
        d.groupby(TARGET)[num_cols]
        .describe()
        .T
    )

    st.dataframe(
        descriptive,
        use_container_width=True
    )


# ============================================================
# TAB 4: KORELASI
# ============================================================

with tab4:

    st.subheader(
        "Korelasi Fitur terhadap Churn"
    )

    # One-hot encoding variabel kategorikal
    X = pd.get_dummies(
        d.drop(
            columns=[
                ID_COL,
                TARGET,
                "TenureGroup"
            ],
            errors="ignore"
        ),
        drop_first=True
    )

    X = X.select_dtypes(
        include="number"
    ).astype(float)

    X["Churn"] = (
        d[TARGET]
        .eq("Yes")
        .astype(int)
        .values
    )

    corr = (
        X.corr(numeric_only=True)["Churn"]
        .drop("Churn")
        .dropna()
        .sort_values()
    )

    if not corr.empty:

        top_corr = pd.concat([
            corr.head(10),
            corr.tail(10)
        ]).drop_duplicates()

        top_corr = (
            top_corr
            .reset_index()
        )

        top_corr.columns = [
            "Fitur",
            "Korelasi"
        ]

        fig = px.bar(
            top_corr,
            x="Korelasi",
            y="Fitur",
            orientation="h",
            color="Korelasi",
            color_continuous_scale="RdBu_r",
            range_color=[-1, 1],
            title="20 Fitur dengan Korelasi Terendah dan Tertinggi terhadap Churn"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Korelasi positif menunjukkan hubungan searah dengan "
            "status churn, sedangkan korelasi negatif menunjukkan "
            "hubungan berlawanan. Korelasi tidak menunjukkan sebab-akibat."
        )

    else:

        st.warning(
            "Korelasi fitur terhadap churn tidak dapat dihitung."
        )

    st.divider()

    st.subheader("Korelasi Antarvariabel Numerik")

    available_num = [
        col for col in num_cols
        if col in d.columns
    ]

    if len(available_num) >= 2:

        numeric_corr = d[available_num].corr()

        fig = px.imshow(
            numeric_corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Heatmap Korelasi Variabel Numerik"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "Jumlah variabel numerik belum mencukupi."
        )


# ============================================================
# TAB 5: RINGKASAN DATA
# ============================================================

with tab5:

    st.subheader("Informasi Dataset")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Informasi umum**")

        info = pd.DataFrame({
            "Keterangan": [
                "Jumlah observasi",
                "Jumlah variabel",
                "Variabel target",
                "Jumlah variabel kategorikal",
                "Jumlah variabel numerik"
            ],
            "Nilai": [
                len(d),
                len(d.columns),
                TARGET,
                len(cat_cols),
                len(num_cols)
            ]
        })

        st.dataframe(
            info,
            use_container_width=True,
            hide_index=True
        )

    with col2:

        st.markdown("**Pemeriksaan missing value**")

        missing = (
            d.isna()
            .sum()
            .reset_index()
        )

        missing.columns = [
            "Variabel",
            "Jumlah Missing"
        ]

        missing = missing[
            missing["Jumlah Missing"] > 0
        ]

        if missing.empty:

            st.success(
                "Tidak ditemukan missing value."
            )

        else:

            st.dataframe(
                missing,
                use_container_width=True,
                hide_index=True
            )

    st.divider()

    st.subheader("Preview Dataset")

    st.dataframe(
        d,
        use_container_width=True,
        hide_index=True
    )

    # Download data hasil filter
    csv = d.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Data Hasil Filter",
        data=csv,
        file_name="telco_churn_filtered.csv",
        mime="text/csv"
    )


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

st.caption(
    "Telco Customer Churn Analysis | Exploratory Data Analysis"
)
