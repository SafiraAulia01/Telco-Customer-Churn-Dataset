import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]  # root repo diprioritaskan

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app_utils import require_data
from src.data import ID_COL, NUM_COLS, TARGET

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")
st.title("📊 Exploratory Data Analysis")

df = require_data()
COLORS = {"No": "#4C78A8", "Yes": "#E4572E"}

# ------------------------------ Filter -----------------------------------------------
with st.sidebar:
    st.header("Filter data")
    f_contract = st.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
    f_internet = st.multiselect("InternetService", sorted(df["InternetService"].unique()), default=sorted(df["InternetService"].unique()))
    f_tenure = st.slider("Tenure (bulan)", int(df.tenure.min()), int(df.tenure.max()), (int(df.tenure.min()), int(df.tenure.max())))

d = df[df["Contract"].isin(f_contract) & df["InternetService"].isin(f_internet) & df["tenure"].between(*f_tenure)].copy()
if d.empty:
    st.warning("Tidak ada data dengan filter ini.")
    st.stop()
d["TenureGroup"] = pd.cut(d["tenure"], [0, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])

k1, k2, k3, k4 = st.columns(4)
k1.metric("Pelanggan (terfilter)", f"{len(d):,}")
k2.metric("Churn rate", f"{(d[TARGET]=='Yes').mean()*100:.1f}%")
k3.metric("Rata-rata tenure", f"{d.tenure.mean():.1f}")
k4.metric("Rata-rata tagihan", f"${d.MonthlyCharges.mean():.2f}")

cat_cols = [c for c in d.columns if d[c].dtype == "object" and c not in (ID_COL, TARGET)]
tab1, tab2, tab3, tab4 = st.tabs(["Distribusi churn", "Kategorikal vs churn", "Numerik vs churn", "Korelasi"])

with tab1:
    a, b = st.columns(2)
    cnt = d[TARGET].value_counts().reset_index()
    cnt.columns = [TARGET, "Jumlah"]
    a.plotly_chart(px.pie(cnt, names=TARGET, values="Jumlah", hole=0.45, color=TARGET,
                          color_discrete_map=COLORS, title="Proporsi churn"))
    g = d.groupby("TenureGroup", observed=True)[TARGET].apply(lambda s: (s == "Yes").mean() * 100).reset_index(name="Churn rate (%)")
    b.plotly_chart(px.bar(g, x="TenureGroup", y="Churn rate (%)", text_auto=".1f",
                          title="Churn rate menurut kelompok tenure (bulan)"))

with tab2:
    col = st.selectbox("Pilih variabel kategorikal", cat_cols, index=cat_cols.index("Contract"))
    a, b = st.columns(2)
    rate = d.groupby(col)[TARGET].apply(lambda s: (s == "Yes").mean() * 100).reset_index(name="Churn rate (%)")
    a.plotly_chart(px.bar(rate.sort_values("Churn rate (%)"), x="Churn rate (%)", y=col, orientation="h",
                          text_auto=".1f", title=f"Churn rate per {col}"))
    cc = d.groupby([col, TARGET]).size().reset_index(name="Jumlah")
    b.plotly_chart(px.bar(cc, x=col, y="Jumlah", color=TARGET, barmode="group",
                          color_discrete_map=COLORS, title=f"Jumlah pelanggan per {col}"))

with tab3:
    col = st.selectbox("Pilih variabel numerik", NUM_COLS + ["NumAddons"])
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(d, x=col, color=TARGET, nbins=40, barmode="overlay", opacity=0.65,
                                color_discrete_map=COLORS, title=f"Distribusi {col}"))
    b.plotly_chart(px.box(d, x=TARGET, y=col, color=TARGET, color_discrete_map=COLORS,
                          title=f"{col} berdasarkan churn"))
    st.dataframe(d.groupby(TARGET)[NUM_COLS + ["NumAddons"]].describe().T)

with tab4:
    X = pd.get_dummies(d.drop(columns=[ID_COL, TARGET, "TenureGroup"]), drop_first=True).astype(float)
    X["Churn"] = (d[TARGET] == "Yes").astype(int).values
    corr = X.corr()["Churn"].drop("Churn").sort_values()
    top = pd.concat([corr.head(10), corr.tail(10)]).reset_index()
    top.columns = ["Fitur", "Korelasi"]
    st.plotly_chart(px.bar(top, x="Korelasi", y="Fitur", orientation="h", color="Korelasi",
                           color_continuous_scale="RdBu_r", range_color=[-0.5, 0.5],
                           title="Korelasi (one-hot) dengan churn — 10 terendah & 10 tertinggi"),
                    )
    st.caption("Korelasi positif = meningkatkan kemungkinan churn; negatif = menurunkan.")
    num_corr = d[NUM_COLS + ["NumAddons"]].corr()
    st.plotly_chart(px.imshow(num_corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                              title="Korelasi antar variabel numerik"))
