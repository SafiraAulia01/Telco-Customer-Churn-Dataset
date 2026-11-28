#!/usr/bin/env bash
# Pemakaian: ./push_to_github.sh https://github.com/<username>/telco-churn-dashboard.git
set -e
[ -z "$1" ] && { echo "Beri URL repo GitHub sebagai argumen"; exit 1; }
git init
git add .
git commit -m "Telco churn: EDA, prediksi, clustering, dashboard Streamlit"
git branch -M main
git remote add origin "$1"
git push -u origin main
