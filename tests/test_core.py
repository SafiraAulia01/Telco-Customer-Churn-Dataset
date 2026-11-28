import numpy as np

from src.clustering import kmedians, kmedoids, METHODS, fit
from src.data import add_features, clean, get_xy
from tests.synthetic import make_synthetic_telco


def test_clean_drops_zero_tenure_and_numeric_total():
    raw = make_synthetic_telco()
    out = clean(raw)
    assert (out["tenure"] > 0).all()
    assert out["TotalCharges"].notna().all()
    assert set(out["SeniorCitizen"].unique()) <= {"Yes", "No"}


def test_features_and_xy():
    df = add_features(clean(make_synthetic_telco()))
    X, y = get_xy(df)
    assert "NumAddons" in X.columns and "customerID" not in X.columns
    assert set(y.unique()) <= {0, 1}


def test_kmedoids_medoids_are_real_points():
    X = np.random.RandomState(0).randn(120, 3)
    X[:60] += 6
    labels, med, cost = kmedoids(X, 2, n_init=2)
    assert len(set(labels)) == 2 and cost > 0
    assert all(0 <= m < len(X) for m in med)


def test_kmedians_matches_textbook_example():
    # contoh di materi: hasil akhir median (2,2) dan (9,8)
    X = np.array([[1, 2], [2, 3], [3, 2], [8, 8], [9, 9], [10, 8]], float)
    labels, centers, _ = kmedians(X, 2, n_init=3)
    got = sorted(map(tuple, centers.tolist()))
    assert got == [(2.0, 2.0), (9.0, 8.0)]


def test_numeric_methods_end_to_end():
    df = add_features(clean(make_synthetic_telco(500)))
    for m in ["K-Means", "K-Medoids", "K-Medians"]:
        r = fit(df, m, 3, n_sample=300)
        assert len(r["labels"]) == len(r["df"]) and r["profile"].shape[0] == 3
        assert METHODS[m]["kind"] == "numeric"
