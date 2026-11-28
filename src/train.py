"""Training & evaluasi model prediksi churn.

Jalankan:  python -m src.train                 (data default di data/)
           python -m src.train --data path.csv --test-size 0.25

Yang dihasilkan di folder models/:
  pipelines/*.joblib       pipeline (preprocessing + model) tiap algoritma
  metrics.csv              perbandingan metrik semua model
  roc_curves.json          kurva ROC
  confusion_matrices.json  confusion matrix
  feature_importance.csv   permutation importance model terbaik
  meta.json                model terbaik, threshold optimal, daftar fitur, dll
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import MODEL_DIR, NUM_COLS, get_xy, load_clean
from .model_io import PIPE_DIR, slug

warnings.filterwarnings("ignore")


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Numerik -> StandardScaler, kategorik -> One-Hot (fit hanya di data train)."""
    num = [c for c in NUM_COLS + ["NumAddons"] if c in X.columns]
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer(
        [("num", StandardScaler(), num),
         ("cat", OneHotEncoder(handle_unknown="ignore"), cat)],
        sparse_threshold=0.0,  # output dense (dibutuhkan GaussianNB)
    )


def get_models(seed: int = 42) -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed),
        "Logistic Regression (balanced)": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=11),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=seed),
        "SVM (RBF)": SVC(probability=True, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "Random Forest (balanced)": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "AdaBoost": AdaBoostClassifier(random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "Voting (LR+GB+Ada)": VotingClassifier(
            estimators=[("lr", LogisticRegression(max_iter=2000)),
                        ("gb", GradientBoostingClassifier(random_state=seed)),
                        ("ada", AdaBoostClassifier(random_state=seed))],
            voting="soft"),
    }
    try:  # XGBoost opsional
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=seed)
    except Exception:
        pass
    return models


def _metrics(y_true, proba, thr=0.5) -> dict:
    pred = (proba >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, proba),
    }


def best_threshold(pipe, X_train, y_train, skf) -> float:
    """Threshold yang memaksimalkan F1 kelas churn, dihitung dari CV pada data train (tanpa menyentuh test)."""
    proba = cross_val_predict(clone(pipe), X_train, y_train, cv=skf, method="predict_proba")[:, 1]
    grid = np.arange(0.10, 0.90, 0.01)
    f1s = [f1_score(y_train, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def main(data_path=None, test_size: float = 0.2, seed: int = 42, cv: int = 5) -> dict:
    t0 = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    df = load_clean(data_path)
    X, y = get_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    skf = StratifiedKFold(cv, shuffle=True, random_state=seed)

    PIPE_DIR.mkdir(parents=True, exist_ok=True)
    rows, roc, cms, fitted = [], {}, {}, {}

    for name, clf in get_models(seed).items():
        t1 = time.time()
        pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        row = {"Model": name, "CV ROC-AUC": cv_auc.mean(), "CV Std": cv_auc.std(), **_metrics(y_test, proba)}
        rows.append(row)

        fpr, tpr, _ = roc_curve(y_test, proba)
        roc[name] = {"fpr": np.round(fpr, 4).tolist(), "tpr": np.round(tpr, 4).tolist(), "auc": float(row["ROC-AUC"])}
        cms[name] = confusion_matrix(y_test, (proba >= 0.5).astype(int)).tolist()
        joblib.dump(pipe, PIPE_DIR / f"{slug(name)}.joblib", compress=3)
        fitted[name] = pipe
        print(f"[{time.time()-t1:5.1f}s] {name:32s} CV-AUC={cv_auc.mean():.4f}  Test-AUC={row['ROC-AUC']:.4f}  F1={row['F1']:.3f}")

    metrics = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)
    metrics.round(4).to_csv(MODEL_DIR / "metrics.csv", index=False)

    best = metrics.loc[0, "Model"]  # dipilih dari CV, bukan dari test
    best_pipe = fitted[best]
    thr = best_threshold(best_pipe, X_train, y_train, skf)
    proba_best = best_pipe.predict_proba(X_test)[:, 1]
    tuned = _metrics(y_test, proba_best, thr)
    cms[f"{best} (threshold optimal)"] = confusion_matrix(y_test, (proba_best >= thr).astype(int)).tolist()

    perm = permutation_importance(best_pipe, X_test, y_test, scoring="roc_auc",
                                  n_repeats=5, random_state=seed)
    imp = (pd.DataFrame({"Fitur": X.columns, "Importance": perm.importances_mean, "Std": perm.importances_std})
           .sort_values("Importance", ascending=False))
    imp.round(5).to_csv(MODEL_DIR / "feature_importance.csv", index=False)

    with open(MODEL_DIR / "roc_curves.json", "w") as f:
        json.dump(roc, f)
    with open(MODEL_DIR / "confusion_matrices.json", "w") as f:
        json.dump(cms, f)
    meta = {
        "best_model": best,
        "best_threshold": round(thr, 2),
        "metrics_at_best_threshold": {k: round(float(v), 4) for k, v in tuned.items()},
        "feature_columns": list(X.columns),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "churn_rate": round(float(y.mean()), 4),
        "test_size": test_size, "seed": seed, "cv_folds": cv,
        "sklearn_version": sklearn.__version__,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(MODEL_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nModel terbaik (CV ROC-AUC): {best} | threshold optimal = {thr:.2f}")
    print(f"Selesai dalam {time.time()-t0:.0f} detik. Artefak di {MODEL_DIR}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv", type=int, default=5)
    a = ap.parse_args()
    main(a.data, a.test_size, a.seed, a.cv)
