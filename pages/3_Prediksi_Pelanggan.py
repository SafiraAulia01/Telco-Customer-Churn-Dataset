import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]  # root repo diprioritaskan

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app_utils import get_pipeline, require_data, require_models
from src.data import ADDON_COLS, prepare_inference
from src.model_io import load_meta, load_metrics

st.set_page_config(page_title="Prediksi Pelanggan", page_icon="🎯", layout="wide")
st.title("🎯 Prediksi Churn Pelanggan")
df = require_data()
require_models()
meta, metrics = load_meta(), load_metrics()

with st.sidebar:
    st.header("Pengaturan model")
    names = list(metrics["Model"])
    model_name = st.selectbox("Model", names, index=names.index(meta["best_model"]))
    thr = st.slider("Threshold churn", 0.05, 0.95, float(meta["best_threshold"]), 0.01,
                    help="Probabilitas ≥ threshold dianggap berisiko churn. Turunkan threshold = lebih banyak churner tertangkap, lebih banyak false alarm.")
pipe = get_pipeline(model_name)
opts = lambda c: sorted(df[c].unique())


def risk_label(p):
    return ("TINGGI", "#D64545") if p >= thr else (("SEDANG", "#E9A23B") if p >= thr * 0.6 else ("RENDAH", "#3BA55D"))


def predict(frame: pd.DataFrame) -> pd.Series:
    X = prepare_inference(frame)[meta["feature_columns"]]
    return pd.Series(pipe.predict_proba(X)[:, 1], index=frame.index)


tab1, tab2 = st.tabs(["Satu pelanggan", "Prediksi massal (CSV)"])

with tab1:
    st.subheader("Data pelanggan")
    a, b, c = st.columns(3)
    with a:
        gender = st.selectbox("Gender", opts("gender"))
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (bulan)", 1, 72, 12)
    with b:
        contract = st.selectbox("Contract", opts("Contract"))
        payment = st.selectbox("Payment method", opts("PaymentMethod"))
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multi = "No phone service" if phone == "No" else st.selectbox("Multiple lines", ["No", "Yes"])
    with c:
        internet = st.selectbox("Internet service", opts("InternetService"))
        addons = {}
        for col in ADDON_COLS:
            addons[col] = "No internet service" if internet == "No" else st.selectbox(col, ["No", "Yes"], key=col)
        monthly = st.number_input("Monthly charges ($)", 18.0, 125.0, 70.0, 0.5)

    total = st.number_input("Total charges ($)", 0.0, 10000.0, float(round(monthly * tenure, 2)), 1.0,
                            help="Default = tenure × monthly charges")
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
        **addons, "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])

    if st.button("🔮 Prediksi", type="primary"):
        p = float(predict(row).iloc[0])
        level, color = risk_label(p)
        g1, g2 = st.columns([1, 1])
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%"},
            title={"text": f"Probabilitas churn — risiko {level}"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "steps": [{"range": [0, thr * 60], "color": "#E8F5E9"},
                             {"range": [thr * 60, thr * 100], "color": "#FFF3E0"},
                             {"range": [thr * 100, 100], "color": "#FDECEA"}],
                   "threshold": {"line": {"color": "black", "width": 3}, "value": thr * 100}}))
        fig.update_layout(height=320, margin=dict(t=60, b=10))
        g1.plotly_chart(fig)
        with g2:
            st.markdown(f"### Risiko **:{'red' if level=='TINGGI' else 'orange' if level=='SEDANG' else 'green'}[{level}]**")
            tips = []
            if contract == "Month-to-month":
                tips.append("Tawarkan promo upgrade ke kontrak **1/2 tahun** (kontrak bulanan = churn tertinggi).")
            if internet == "Fiber optic" and addons["TechSupport"] == "No":
                tips.append("Fiber optic tanpa **Tech Support** — tawarkan paket dukungan teknis gratis/diskon.")
            if internet != "No" and addons["OnlineSecurity"] == "No":
                tips.append("Belum memakai **Online Security** — bundling keamanan terbukti berkaitan dengan churn lebih rendah.")
            if payment == "Electronic check":
                tips.append("Bayar via **electronic check** — dorong ke pembayaran otomatis (kartu/bank) dengan insentif.")
            if tenure <= 12:
                tips.append("Pelanggan **baru** (≤ 12 bulan) — jalankan program onboarding & follow-up proaktif.")
            st.markdown("**Saran tindakan retensi:**")
            for t in tips or ["Profil relatif aman — pertahankan layanan dan pantau berkala."]:
                st.markdown(f"- {t}")

with tab2:
    st.markdown("Unggah CSV dengan **kolom yang sama seperti dataset asli** "
                "(`gender … MonthlyCharges, TotalCharges`; `customerID` dan `Churn` opsional).")
    up = st.file_uploader("File CSV", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up)
            miss = [c for c in meta["feature_columns"] if c != "NumAddons" and c not in raw.columns]
            if miss:
                st.error(f"Kolom hilang: {miss}")
            else:
                out = raw.copy()
                out["ChurnProbability"] = predict(raw).round(4)
                out["RiskLevel"] = out["ChurnProbability"].apply(lambda p: risk_label(p)[0])
                out["PredictedChurn"] = (out["ChurnProbability"] >= thr).map({True: "Yes", False: "No"})
                st.success(f"{len(out):,} pelanggan diprediksi. Berisiko tinggi: {(out.RiskLevel=='TINGGI').sum():,}")
                st.dataframe(out.sort_values("ChurnProbability", ascending=False).head(200))
                st.download_button("⬇️ Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                                   "hasil_prediksi_churn.csv", "text/csv")
        except Exception as e:  # noqa: BLE001
            st.error(f"Gagal memproses file: {e}")
