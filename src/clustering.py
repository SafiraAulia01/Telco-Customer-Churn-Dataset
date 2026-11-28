"""Segmentasi pelanggan: K-Means, K-Medoids, K-Medians, K-Modes, K-Prototypes.

K-Medoids & K-Medians diimplementasikan sendiri dengan NumPy/SciPy (tanpa pyclustering /
scikit-learn-extra yang sering bermasalah versi). K-Modes & K-Prototypes memakai paket `kmodes`.

CLI :  python -m src.clustering --k 3     # ringkasan perbandingan semua metode -> models/cluster_comparison.csv
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.preprocessing import StandardScaler

from .data import MODEL_DIR, NUM_COLS, TARGET, load_clean

CLUSTER_NUM = list(NUM_COLS)
CLUSTER_CAT = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
PROFILE_CAT = ["Contract", "InternetService", "PaymentMethod"]

METHODS = {
    "K-Means":      {"kind": "numeric", "metric": "euclidean"},
    "K-Medoids":    {"kind": "numeric", "metric": "manhattan"},
    "K-Medians":    {"kind": "numeric", "metric": "manhattan"},
    "K-Modes":      {"kind": "categorical", "metric": None},
    "K-Prototypes": {"kind": "mixed", "metric": None},
}


# --------------------------------------------------------------------------------------
# Implementasi K-Medoids (alternating / Voronoi iteration) & K-Medians
# --------------------------------------------------------------------------------------
def _init_medoids_pp(D: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    """Inisialisasi ala k-means++: medoid berikutnya dipilih proporsional terhadap jarak ke medoid terdekat."""
    n = D.shape[0]
    med = [rng.randint(n)]
    for _ in range(1, k):
        d = D[:, med].min(axis=1)
        p = d / d.sum() if d.sum() > 0 else np.full(n, 1 / n)
        med.append(rng.choice(n, p=p))
    return np.array(med)


def kmedoids(X: np.ndarray, k: int, metric: str = "manhattan", max_iter: int = 100,
             n_init: int = 5, seed: int = 42):
    """Return (labels, indeks_medoid, cost). Cost = total jarak titik ke medoid klasternya."""
    D = pairwise_distances(X, metric=metric)
    n = len(X)
    best = None
    for i in range(n_init):
        rng = np.random.RandomState(seed + i)
        med = _init_medoids_pp(D, k, rng)
        for _ in range(max_iter):
            labels = D[:, med].argmin(axis=1)
            new = med.copy()
            for j in range(k):
                idx = np.where(labels == j)[0]
                if len(idx) == 0:
                    continue
                # kandidat medoid baru = anggota klaster dengan total jarak terkecil
                new[j] = idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]
            if np.array_equal(new, med):
                break
            med = new
        labels = D[:, med].argmin(axis=1)
        cost = float(D[np.arange(n), med[labels]].sum())
        if best is None or cost < best[2]:
            best = (labels, med, cost)
    return best


def kmedians(X: np.ndarray, k: int, max_iter: int = 100, n_init: int = 5, seed: int = 42):
    """Return (labels, centers(median per fitur), cost). Jarak Manhattan (cityblock)."""
    best = None
    for i in range(n_init):
        rng = np.random.RandomState(seed + i)
        centers = X[rng.choice(len(X), k, replace=False)]
        for _ in range(max_iter):
            labels = cdist(X, centers, metric="cityblock").argmin(axis=1)
            new = np.array([np.median(X[labels == j], axis=0) if np.any(labels == j) else centers[j]
                            for j in range(k)])
            if np.allclose(new, centers):
                break
            centers = new
        dist = cdist(X, centers, metric="cityblock")
        labels = dist.argmin(axis=1)
        cost = float(dist[np.arange(len(X)), labels].sum())
        if best is None or cost < best[2]:
            best = (labels, centers, cost)
    return best


# --------------------------------------------------------------------------------------
# Persiapan data & fungsi inti
# --------------------------------------------------------------------------------------
def prepare(df: pd.DataFrame, method: str, n_sample: int = 2500, seed: int = 42):
    """Return (df_dipakai, X_num_scaled, X_cat_str, scaler). K-Medoids memakai sampel (matriks jarak O(n^2))."""
    d = df
    if method == "K-Medoids" and len(df) > n_sample:
        d = df.sample(n_sample, random_state=seed)
    d = d.reset_index(drop=True)
    kind = METHODS[method]["kind"]
    Xnum, Xcat, scaler = None, None, None
    if kind in ("numeric", "mixed"):
        scaler = StandardScaler()
        Xnum = scaler.fit_transform(d[CLUSTER_NUM].astype(float))
    if kind in ("categorical", "mixed"):
        Xcat = d[CLUSTER_CAT].astype(str).to_numpy()
    return d, Xnum, Xcat, scaler


def _cluster(method, Xnum, Xcat, k, seed=42, gamma=None, n_init=3):
    """Return (labels, cost, centers_or_None)."""
    if method == "K-Means":
        m = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=seed).fit(Xnum)
        return m.labels_, float(m.inertia_), m.cluster_centers_
    if method == "K-Medoids":
        labels, med, cost = kmedoids(Xnum, k, "manhattan", seed=seed)
        return labels, cost, Xnum[med]
    if method == "K-Medians":
        labels, centers, cost = kmedians(Xnum, k, seed=seed)
        return labels, cost, centers
    if method == "K-Modes":
        from kmodes.kmodes import KModes
        m = KModes(n_clusters=k, init="Huang", n_init=n_init, random_state=seed)
        labels = m.fit_predict(Xcat)
        return np.asarray(labels, dtype=int), float(m.cost_), m.cluster_centroids_
    if method == "K-Prototypes":
        from kmodes.kprototypes import KPrototypes
        n_num = Xnum.shape[1]
        Xm = np.empty((len(Xnum), n_num + Xcat.shape[1]), dtype=object)
        Xm[:, :n_num] = Xnum
        Xm[:, n_num:] = Xcat
        m = KPrototypes(n_clusters=k, init="Huang", n_init=n_init, gamma=gamma, random_state=seed)
        labels = m.fit_predict(Xm, categorical=list(range(n_num, Xm.shape[1])))
        return np.asarray(labels, dtype=int), float(m.cost_), None
    raise ValueError(method)


def _silhouette(method, Xnum, labels, seed=42, max_n=3000):
    metric = METHODS[method]["metric"]
    if metric is None or Xnum is None or len(set(labels)) < 2:
        return float("nan")
    return float(silhouette_score(Xnum, labels, metric=metric,
                                  sample_size=min(len(Xnum), max_n), random_state=seed))


def project_2d(Xnum, Xcat, seed=42) -> np.ndarray:
    """Proyeksi PCA 2D untuk visualisasi (kategorik di-one-hot dulu)."""
    parts = []
    if Xnum is not None:
        parts.append(np.asarray(Xnum, dtype=float))
    if Xcat is not None:
        parts.append(pd.get_dummies(pd.DataFrame(Xcat).astype(str)).to_numpy(dtype=float))
    return PCA(n_components=2, random_state=seed).fit_transform(np.hstack(parts))


def sweep_k(df, method, k_values=range(2, 9), seed=42, n_sample=2500, gamma=None, n_init=2) -> pd.DataFrame:
    """Evaluasi beberapa nilai K (untuk Elbow & Silhouette)."""
    d, Xnum, Xcat, _ = prepare(df, method, n_sample, seed)
    rows = []
    for k in k_values:
        labels, cost, _ = _cluster(method, Xnum, Xcat, k, seed, gamma, n_init)
        rows.append({"K": k, "Cost": cost, "Silhouette": _silhouette(method, Xnum, labels, seed)})
    return pd.DataFrame(rows)


def profile_clusters(d: pd.DataFrame, labels) -> pd.DataFrame:
    """Profil tiap klaster: ukuran, churn rate, rata-rata numerik, modus kategorik."""
    t = d.copy()
    t["Cluster"] = labels
    g = t.groupby("Cluster")
    out = pd.DataFrame({"Jumlah": g.size()})
    out["% Pelanggan"] = out["Jumlah"] / len(t) * 100
    out["Churn rate (%)"] = g[TARGET].apply(lambda s: (s == "Yes").mean() * 100)
    for c in CLUSTER_NUM + ["NumAddons"]:
        if c in t:
            out[f"Rata-rata {c}"] = g[c].mean()
    for c in PROFILE_CAT:
        out[f"Modus {c}"] = g[c].agg(lambda s: s.mode().iat[0])
    return out.round(2)


def fit(df, method, k, seed=42, n_sample=2500, gamma=None, n_init=3) -> dict:
    """Jalankan satu algoritma dan kembalikan semua yang dibutuhkan dashboard."""
    t0 = time.time()
    d, Xnum, Xcat, scaler = prepare(df, method, n_sample, seed)
    labels, cost, centers = _cluster(method, Xnum, Xcat, k, seed, gamma, n_init)

    centers_df = None
    if centers is not None and scaler is not None:  # kembalikan ke satuan asli
        centers_df = pd.DataFrame(scaler.inverse_transform(centers), columns=CLUSTER_NUM).round(2)
        centers_df.index.name = "Cluster"
    elif method == "K-Modes" and centers is not None:
        centers_df = pd.DataFrame(centers, columns=CLUSTER_CAT)
        centers_df.index.name = "Cluster"

    return {
        "method": method, "k": k, "df": d, "labels": np.asarray(labels, dtype=int),
        "cost": cost, "silhouette": _silhouette(method, Xnum, labels, seed),
        "proj": project_2d(Xnum, Xcat, seed), "centers": centers_df,
        "profile": profile_clusters(d, labels), "seconds": round(time.time() - t0, 1),
    }


def compare_all(df, k=3, seed=42, n_sample=2500) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        r = fit(df, m, k, seed, n_sample, n_init=2)
        churn = r["profile"]["Churn rate (%)"]
        feats = {"numeric": "Numerik", "categorical": "Kategorik", "mixed": "Numerik + Kategorik"}[METHODS[m]["kind"]]
        rows.append({"Metode": m, "Fitur": feats, "Jumlah data": len(r["df"]), "K": k,
                     "Cost": round(r["cost"], 1), "Silhouette": round(r["silhouette"], 3),
                     "Churn min (%)": churn.min(), "Churn max (%)": churn.max(),
                     "Selisih churn (pp)": round(churn.max() - churn.min(), 1), "Waktu (dtk)": r["seconds"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    res = compare_all(load_clean(), a.k, a.seed)
    res.to_csv(MODEL_DIR / "cluster_comparison.csv", index=False)
    print(res.to_string(index=False))
