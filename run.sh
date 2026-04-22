#!/usr/bin/env bash
# Yong'inlarni erta aniqlash dasturini ishga tushirish (Linux/Mac)
set -e

echo "========================================"
echo "  Yong'inni Erta Aniqlash Tizimi"
echo "========================================"

if [ ! -d "venv" ]; then
    echo "[1/3] Virtual muhit yaratilmoqda..."
    python3 -m venv venv
fi

# shellcheck disable=SC1091
source venv/bin/activate

echo "[2/3] Bog'liqliklar tekshirilmoqda..."
pip install -q -r requirements.txt

echo "[3/3] Brauzerda ochilmoqda..."
streamlit run app/main.py
