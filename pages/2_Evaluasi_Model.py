import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]  # root repo diprioritaskan

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.app_utils import require_data, require_models
from src.model_io import load_importance, load_json, load_meta, load_metrics

st.set_page_config(page_title="Evaluasi Model", page_icon="🤖", layout="wide")
st.title("🤖 Evaluasi Model Prediksi Churn")
require_data()
require_models()

meta, metrics = load_meta(), load_metrics()

st.markdown(
    f"""
**Setup:** split stratified {int((1-meta['test_size'])*100)}/{int(meta['test_size']*100)} (train **{meta['n_train']:,}**, test **{meta['n_test']:,}**),
CV {meta['cv_folds']}-fold, preprocessing (StandardScaler + One-Hot) ada **di dalam pipeline** sehingga tidak ada *data leakage*.
Model terbaik dipilih dari **CV ROC-AUC** (bukan dari data test).
"""
)
best = meta["best_model"]
m = meta["metrics_at_best_threshold"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Model terbaik", best)
c2.metric("Threshold optimal", meta["best_threshold"], help="Memaksimalkan F1 churn lewat CV di data train")
c3.metric("Recall @ threshold", f"{m['Recall']:.3f}")
c4.metric("Precision @ threshold", f"{m['Precision']:.3f}")
c5.metric("ROC-AUC (test)", f"{m['ROC-AUC']:.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["Perbandingan model", "Kurva ROC", "Confusion matrix", "Fitur terpenting"])

with tab1:
    show = metrics.copy()
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns if c != "Model"})
                 .highlight_max(subset=[c for c in show.columns if c not in ("Model", "CV Std")], color="#CDEAC0"),
                 hide_index=True)
    metric = st.selectbox("Metrik untuk grafik", ["ROC-AUC", "F1", "Recall", "Precision", "Accuracy", "CV ROC-AUC"])
    st.plotly_chart(px.bar(show.sort_values(metric), x=metric, y="Model", orientation="h", text_auto=".3f",
                           title=f"{metric} per model (data test)"))
    st.info("**Catatan:** data tidak seimbang (~27% churn), jadi *accuracy* menyesatkan. "
            "Perhatikan **Recall** (berapa churner yang tertangkap), **F1** dan **ROC-AUC**.")

with tab2:
    roc = load_json("roc_curves.json")
    default = list(metrics["Model"].head(4))
    pick = st.multiselect("Model", list(roc), default=default)
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
    for n in pick:
        fig.add_scatter(x=roc[n]["fpr"], y=roc[n]["tpr"], mode="lines", name=f"{n} (AUC={roc[n]['auc']:.3f})")
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=520, title="Kurva ROC (data test)")
    st.plotly_chart(fig)

with tab3:
    cms = load_json("confusion_matrices.json")
    name = st.selectbox("Model", list(cms), index=list(cms).index(f"{best} (threshold optimal)"))
    cm = pd.DataFrame(cms[name], index=["Aktual: Tidak churn", "Aktual: Churn"], columns=["Prediksi: Tidak churn", "Prediksi: Churn"])
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title=f"Confusion matrix — {name}"))
    tn, fp, fn, tp = cm.values.ravel()
    st.markdown(f"Dari **{tp+fn}** pelanggan yang benar-benar churn, model menangkap **{tp}** (recall {tp/(tp+fn):.1%}); "
                f"**{fp}** pelanggan setia salah ditandai berisiko.")

with tab4:
    imp = load_importance().head(15).sort_values("Importance")
    st.plotly_chart(px.bar(imp, x="Importance", y="Fitur", orientation="h", error_x="Std",
                           title=f"Permutation importance — {best} (penurunan ROC-AUC saat fitur diacak)"),
                    )
