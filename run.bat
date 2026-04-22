@echo off
REM Yong'inlarni erta aniqlash dasturini ishga tushirish (Windows)
chcp 65001 > nul
echo ========================================
echo   Yong'inni Erta Aniqlash Tizimi
echo ========================================
echo.

REM Virtual muhitni tekshirish
if not exist "venv\" (
    echo [1/3] Virtual muhit yaratilmoqda...
    python -m venv venv
)

call venv\Scripts\activate.bat

REM Bog'liqliklarni o'rnatish
echo [2/3] Bog'liqliklar tekshirilmoqda...
pip install -q -r requirements.txt

REM Streamlit ilovasini ishga tushirish
echo [3/3] Brauzerda ochilmoqda...
echo.
streamlit run app\main.py

pause
