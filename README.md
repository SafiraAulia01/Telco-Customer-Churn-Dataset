# 📡 Telco Customer Churn — Prediksi, Segmentasi & Dashboard Streamlit

Proyek end-to-end pada dataset [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data)
(7.043 pelanggan, 21 kolom):

1. **EDA** — pola churn menurut kontrak, layanan, pembayaran, tenure, dll.
2. **Prediksi churn** — 13 algoritma (Logistic Regression, KNN, Naive Bayes, Decision Tree, SVM, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, XGBoost, Voting, varian *balanced*) dalam satu pipeline bebas *data leakage*.
3. **Clustering / segmentasi** — **K-Means, K-Medoids, K-Medians, K-Modes, K-Prototypes** + profil tiap segmen.
4. **Dashboard Streamlit** — 5 halaman interaktif, termasuk form prediksi & prediksi massal via CSV.

## Struktur repo

```
telco-churn-dashboard/
├── app.py                      # Halaman utama Streamlit
├── pages/
│   ├── 1_EDA.py                # Eksplorasi data + filter
│   ├── 2_Evaluasi_Model.py     # Perbandingan model, ROC, confusion matrix, importance
│   ├── 3_Prediksi_Pelanggan.py # Form prediksi + batch CSV
│   ├── 4_Clustering.py         # 5 algoritma clustering + perbandingan
│   └── 5_Kesimpulan.py         # Temuan & rekomendasi bisnis
├── src/
│   ├── data.py                 # load, cleaning, feature engineering
│   ├── train.py                # training & evaluasi semua model
│   ├── clustering.py           # K-Means/Medoids/Medians/Modes/Prototypes
│   ├── model_io.py, app_utils.py
├── tests/                      # unit test (pytest) dengan data sintetis
├── data/                       # taruh CSV Kaggle di sini
├── models/                     # artefak hasil training (dibuat otomatis)
├── .streamlit/config.toml
└── requirements.txt
```

## Menjalankan di lokal

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) taruh CSV di data/WA_Fn-UseC_-Telco-Customer-Churn.csv
# 2) latih model (1-3 menit) -> mengisi folder models/
python -m src.train
# 3) (opsional) ringkasan perbandingan clustering -> models/cluster_comparison.csv
python -m src.clustering --k 3
# 4) jalankan dashboard
streamlit run app.py
```

Jika langkah 2 dilewati, dashboard akan melatih model otomatis saat halaman model pertama dibuka.
Uji kode: `pytest -q`.

## Upload ke GitHub

```bash
git init
git add .
git commit -m "Telco churn: EDA, prediksi, clustering, dashboard Streamlit"
git branch -M main
git remote add origin https://github.com/<username>/telco-churn-dashboard.git
git push -u origin main
```

Pastikan `data/*.csv` dan `models/` ikut ter-commit (model ±10–20 MB, di bawah batas 100 MB GitHub).
Jika `models/pipelines` terlalu besar, tambahkan ke `.gitignore`; dashboard akan melatih ulang otomatis.

## Deploy ke Streamlit Community Cloud

1. Buka <https://share.streamlit.io> → **New app** → hubungkan akun GitHub.
2. Pilih repo `telco-churn-dashboard`, branch `main`, **Main file path: `app.py`**.
3. **Deploy**. Dependensi dibaca dari `requirements.txt`.

## Keputusan metodologi (dan perbaikan dari notebook referensi)

| Topik | Notebook referensi | Proyek ini |
|---|---|---|
| Missing `TotalCharges` | `df.fillna(mean)` tanpa disimpan (tidak berefek) | 11 baris `tenure=0` dibuang secara eksplisit; imputasi cadangan `Monthly × tenure` |
| Encoding | LabelEncoder pada semua kategori (memberi urutan palsu) | One-Hot di dalam pipeline |
| Scaling | Terpisah dari model | `StandardScaler` dalam `Pipeline` → fit hanya pada data train |
| Pemilihan model | Membandingkan accuracy di test | CV 5-fold ROC-AUC di data train; test hanya untuk laporan akhir |
| Ketidakseimbangan kelas | Diabaikan | Metrik Recall/F1/ROC-AUC, varian `balanced`, **threshold optimal** dari CV |
| Interpretasi | — | Permutation importance pada model terbaik |
| Decision Tree | Tanpa batas (overfit, acc 0.73) | `max_depth=5`, `min_samples_leaf=20` |
| `max_features="auto"` | Dihapus di sklearn baru | Tidak dipakai |

### Clustering

| Metode | Fitur | Jarak | Pusat |
|---|---|---|---|
| K-Means | tenure, MonthlyCharges, TotalCharges (standardisasi) | Euclidean | mean |
| K-Medoids | idem (sampel acak ≤ 4000, matriks jarak O(n²)) | Manhattan | medoid (data asli) |
| K-Medians | idem | Manhattan | median per fitur |
| K-Modes | 16 atribut kategorik | simple matching | modus |
| K-Prototypes | numerik + kategorik | Euclidean² + γ·matching | mean + modus |

`Churn` **tidak** dipakai membentuk klaster; hanya dipakai sesudahnya untuk memprofil segmen.
K-Medoids dan K-Medians ditulis sendiri (NumPy/SciPy) sehingga tidak bergantung pada `pyclustering` / `scikit-learn-extra`.
Pemilihan K: Elbow (cost) dan Silhouette (hanya fitur numerik).

## Troubleshooting

- **`FileNotFoundError` dataset** → pastikan nama file persis `WA_Fn-UseC_-Telco-Customer-Churn.csv` di `data/`.
- **Halaman K-Modes/K-Prototypes lambat** → matikan centang grafik pemilihan K, atau kecilkan K.
- **Error versi scikit-learn saat memuat model** → jalankan ulang `python -m src.train` di environment yang sama.
