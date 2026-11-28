
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app_utils import require_data
from src.data import ID_COL, NUM_COLS, TARGET


# ============================================================
# KONFIGURASI
# ============================================================

st.set_page_config(
    page_title="EDA",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Exploratory Data Analysis")
st.caption("Analisis karakteristik pelanggan dan faktor yang berkaitan dengan churn.")

df = require_data().copy()

COLORS = {
    "No": "#4C78A8",
    "Yes": "#E4572E"
}

# Bersihkan nama kolom
df.columns = df.columns.astype(str).str.strip()

# Validasi kolom wajib
required_cols = [
    ID_COL,
    TARGET,
    "Contract",
    "InternetService",
    "tenure",
    "MonthlyCharges"
]

missing_cols = [c for c in required_cols if c not in df.columns]

if missing_cols:
    st.error(f"Kolom berikut tidak ditemukan: {missing_cols}")
    st.write("Kolom yang tersedia:", df.columns.tolist())
    st.stop()

# Pastikan tipe data numerik
df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)

df = df.dropna(subset=["tenure", "MonthlyCharges", TARGET])

# ============================================================
# FITUR TAMBAHAN
# ============================================================

# Menghitung jumlah layanan tambahan
addon_cols = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

available_addons = [c for c in addon_cols if c in df.columns]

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
# FILTER
# ============================================================

with st.sidebar:
    st.header("Filter data")

    f_contract = st.multiselect(
        "Contract",
        options=sorted(df["Contract"].dropna().unique().tolist()),
        default=sorted(df["Contract"].dropna().unique().tolist())
    )

    f_internet = st.multiselect(
        "InternetService",
        options=sorted(
            df["InternetService"].dropna().unique().tolist()
        ),
        default=sorted(
            df["InternetService"].dropna().unique().tolist()
        )
    )

    min_tenure = int(df["tenure"].min())
    max_tenure = int(df["tenure"].max())

    f_tenure = st.slider(
        "Tenure (bulan)",
        min_value=min_tenure,
        max_value=max_tenure,
        value=(min_tenure, max_tenure)
    )

d = df[
    df["Contract"].isin(f_contract)
    & df["InternetService"].isin(f_internet)
    & df["tenure"].between(*f_tenure)
].copy()

if d.empty:
    st.warning("Tidak ada data dengan filter ini.")
    st.stop()

# ============================================================
# KELOMPOK TENURE
# ============================================================

d["TenureGroup"] = pd.cut(
    d["tenure"],
    bins=[-1, 12, 24, 48, float("inf")],
    labels=["0-12", "13-24", "25-48", "49+"]
)

# ============================================================
# KPI
# ============================================================

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Pelanggan (terfilter)",
    f"{len(d):,}"
)

k2.metric(
    "Churn rate",
    f"{(d[TARGET] == 'Yes').mean() * 100:.1f}%"
)

k3.metric(
    "Rata-rata tenure",
    f"{d['tenure'].mean():.1f} bulan"
)

k4.metric(
    "Rata-rata tagihan",
    f"${d['MonthlyCharges'].mean():.2f}"
)

st.divider()

# ============================================================
# IDENTIFIKASI VARIABEL
# ============================================================

exclude_cols = [ID_COL, TARGET, "TenureGroup"]

cat_cols = [
    c for c in d.columns
    if (
        pd.api.types.is_object_dtype(d[c])
        or isinstance(d[c].dtype, pd.CategoricalDtype)
    )
    and c not in exclude_cols
]

num_cols = [
    c for c in NUM_COLS + ["NumAddons"]
    if c in d.columns
    and pd.api.types.is_numeric_dtype(d[c])
]

if not cat_cols:
    st.error("Tidak ditemukan variabel kategorikal.")
    st.stop()

if not num_cols:
    st.error("Tidak ditemukan variabel numerik.")
    st.stop()

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "Distribusi churn",
    "Kategorikal vs churn",
    "Numerik vs churn",
    "Korelasi"
])

# ============================================================
# TAB 1: DISTRIBUSI CHURN
# ============================================================

with tab1:

    a, b = st.columns(2)

    cnt = (
        d[TARGET]
        .value_counts()
        .rename_axis(TARGET)
        .reset_index(name="Jumlah")
    )

    a.plotly_chart(
        px.pie(
            cnt,
            names=TARGET,
            values="Jumlah",
            hole=0.45,
            color=TARGET,
            color_discrete_map=COLORS,
            title="Proporsi churn"
        ),
        use_container_width=True
    )

    g = (
        d.groupby("TenureGroup", observed=True)[TARGET]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index(name="Churn rate (%)")
    )

    b.plotly_chart(
        px.bar(
            g,
            x="TenureGroup",
            y="Churn rate (%)",
            text_auto=".1f",
            title="Churn rate menurut kelompok tenure"
        ),
        use_container_width=True
    )

# ============================================================
# TAB 2: KATEGORIKAL VS CHURN
# ============================================================

with tab2:

    default_col = (
        "Contract" if "Contract" in cat_cols else cat_cols[0]
    )

    col = st.selectbox(
        "Pilih variabel kategorikal",
        options=cat_cols,
        index=cat_cols.index(default_col)
    )

    a, b = st.columns(2)

    rate = (
        d.groupby(col, observed=True)[TARGET]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index(name="Churn rate (%)")
    )

    a.plotly_chart(
        px.bar(
            rate.sort_values("Churn rate (%)"),
            x="Churn rate (%)",
            y=col,
            orientation="h",
            text_auto=".1f",
            title=f"Churn rate berdasarkan {col}"
        ),
        use_container_width=True
    )

    cc = (
        d.groupby([col, TARGET], observed=True)
        .size()
        .reset_index(name="Jumlah")
    )

    b.plotly_chart(
        px.bar(
            cc,
            x=col,
            y="Jumlah",
            color=TARGET,
            barmode="group",
            color_discrete_map=COLORS,
            title=f"Jumlah pelanggan berdasarkan {col}"
        ),
        use_container_width=True
    )

# ============================================================
# TAB 3: NUMERIK VS CHURN
# ============================================================

with tab3:

    col = st.selectbox(
        "Pilih variabel numerik",
        options=num_cols
    )

    a, b = st.columns(2)

    a.plotly_chart(
        px.histogram(
            d,
            x=col,
            color=TARGET,
            nbins=40,
            barmode="overlay",
            opacity=0.65,
            color_discrete_map=COLORS,
            title=f"Distribusi {col}"
        ),
        use_container_width=True
    )

    b.plotly_chart(
        px.box(
            d,
            x=TARGET,
            y=col,
            color=TARGET,
            color_discrete_map=COLORS,
            title=f"{col} berdasarkan churn"
        ),
        use_container_width=True
    )

    st.subheader("Statistik deskriptif berdasarkan churn")

    st.dataframe(
        d.groupby(TARGET)[num_cols].describe().T,
        use_container_width=True
    )

# ============================================================
# TAB 4: KORELASI
# ============================================================

with tab4:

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

    X = X.select_dtypes(include="number").astype(float)

    X["Churn"] = (
        d[TARGET].eq("Yes").astype(int).values
    )

    corr = (
        X.corr(numeric_only=True)["Churn"]
        .drop("Churn")
        .dropna()
        .sort_values()
    )

    if not corr.empty:

        top = pd.concat([
            corr.head(10),
            corr.tail(10)
        ]).drop_duplicates().reset_index()

        top.columns = ["Fitur", "Korelasi"]

        st.plotly_chart(
            px.bar(
                top,
                x="Korelasi",
                y="Fitur",
                orientation="h",
                color="Korelasi",
                color_continuous_scale="RdBu_r",
                range_color=[-0.5, 0.5],
                title="Korelasi fitur dengan churn"
            ),
            use_container_width=True
        )

        st.caption(
            "Korelasi positif menunjukkan hubungan searah dengan churn, "
            "sedangkan korelasi negatif menunjukkan hubungan berlawanan. "
            "Korelasi tidak membuktikan hubungan sebab-akibat."
        )

    else:
        st.warning("Korelasi tidak dapat dihitung.")

    available_num = [
        c for c in num_cols
        if c in d.columns
    ]

    if len(available_num) >= 2:

        num_corr = d[available_num].corr()

        st.plotly_chart(
            px.imshow(
                num_corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Korelasi antarvariabel numerik"
            ),
            use_container_width=True
        )
