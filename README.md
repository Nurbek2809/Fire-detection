# 🔥 Yong'inlarni Erta Aniqlash bo'yicha Intellektual Dastur

> Diplom ishi · 2026 · YOLOv8 + OpenCV + Streamlit

Mazkur dastur sun'iy intellekt (kompyuter ko'rish) yordamida **rasm**, **video** va **veb-kamera** oqimidan **olov** hamda **tutun**ni real vaqt rejimida aniqlovchi tizimdir. Aniqlangan tahdidga qarab tizim avtomatik ravishda **ovozli signal**, **snapshot saqlash** va **hodisalar jurnali** yuritish funksiyalarini bajaradi.

---

## 📁 Loyiha tuzilmasi

```
Diplom ishi 2/
├── app/
│   ├── __init__.py
│   ├── detector.py          # YOLOv8 + HSV asosidagi aniqlash moduli
│   ├── alerts.py            # Audio signal, snapshot, jurnal
│   └── main.py              # Streamlit veb-interfeys
├── data/
│   └── samples/             # Demo rasmlar (sintetik yoki haqiqiy)
├── docs/
│   └── tushuntirish_xati.md # Diplom ishi uchun matn
├── models/                  # YOLO model fayllari (.pt)
├── snapshots/               # Avtomatik saqlangan kadrlar + events.csv
├── tests/
│   ├── generate_samples.py  # Sintetik demo rasm generatori
│   └── test_detector.py     # Birlik testlari
├── .streamlit/
│   └── config.toml          # UI mavzu sozlamalari
├── requirements.txt
├── run.bat                  # Windows uchun ishga tushirish
├── run.sh                   # Linux/Mac uchun ishga tushirish
└── README.md
```

---

## 🚀 Tezkor ishga tushirish

### Windows

```cmd
run.bat
```

### Linux / macOS

```bash
chmod +x run.sh
./run.sh
```

### Qo'lda

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# yoki: source venv/bin/activate  (Linux/Mac)

pip install -r requirements.txt

# Demo rasmlarni yaratish (ixtiyoriy)
python tests/generate_samples.py

# Dasturni ishga tushirish
streamlit run app/main.py
```

Brauzerda avtomatik ochiladi: <http://localhost:8501>

---

## ⚙️ Tizim talablari

| Komponent | Minimal | Tavsiya |
|-----------|---------|---------|
| Python | 3.10 | 3.11+ |
| RAM | 4 GB | 8 GB |
| Disk | 2 GB | 5 GB |
| CPU | 2 yadroli | 4+ yadroli |
| GPU | shart emas | NVIDIA CUDA (tezroq inferens) |

Birinchi ishga tushirishda `ultralytics` paket COCO datasetida o'qitilgan `yolov8n.pt` modelini avtomatik yuklab oladi (~6 MB).

---

## 🎯 Asosiy imkoniyatlar

### 1. Bosh sahifa
- Loyiha tavsifi va texnologiyalar ro'yxati
- Tahdid darajalari ko'rsatkichi
- Tezkor demo (namuna rasmlar bilan)

### 2. 🖼️ Rasm tahlili
- JPG / PNG / BMP fayllarni yuklash
- Bbox + ishonch foizi bilan annotatsiya
- Aniqlangan obyektlar jadvali
- Annotatsiyalangan rasmni yuklab olish

### 3. 🎞️ Video tahlili
- MP4 / AVI / MOV / MKV qo'llab-quvvatlanadi
- Kadr-kadr aniqlash + interaktiv vaqt diagrammasi
- FPS va tahlil tezligi statistikasi

### 4. 📷 Veb-kamera
- **Snapshot rejimi**: brauzer kameradan bitta kadr
- **Doimiy oqim**: OpenCV orqali real vaqt monitoring
- Ovozli signal va avtomatik snapshot

### 5. 📋 Hodisalar tarixi
- Barcha aniqlashlar CSV jurnalga yoziladi
- Kunlar bo'yicha statistik diagramma
- Jurnalni CSV sifatida yuklab olish

### 6. ⚙️ Sozlamalar (yon panel)
- Aniqlik chegarasi (confidence)
- IoU
- Kadr o'tkazib yuborish
- Ovoz va snapshot toggleri

---

## 🧠 Aniqlash algoritmi

```
Kirish (rasm/kadr)
        │
        ▼
┌──────────────────────┐
│   YOLOv8 inference   │ ──▶  Bbox + class + confidence
└──────────┬───────────┘
           │
           ▼ (agar maxsus olov klassi bo'lmasa)
┌──────────────────────┐
│   HSV rang tahlili   │ ──▶  Olov rangli mintaqalar
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Tahdid darajalash   │ ──▶  XAVFSIZ / DIQQAT / XAVFLI / KRITIK
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Alarm + Log + UI    │
└──────────────────────┘
```

### Tahdid darajalari mantig'i

| Daraja | Sharti |
|--------|--------|
| **XAVFSIZ** | Hech qanday olov/tutun aniqlanmadi |
| **DIQQAT** | Faqat tutun aniqlandi |
| **XAVFLI** | Olov bor, lekin ishonch < 70% |
| **KRITIK** | Olov bor va ishonch ≥ 70% — sirena ishga tushadi |

---

## 🎓 Modelni yaxshilash (fine-tuning)

Hozir dastur ikki rejimda ishlaydi:

1. **Universal rejim** (default) — COCO modelida o'qitilgan `yolov8n.pt` + HSV fallback. Tez, lekin aniqlik o'rtacha.
2. **Maxsus rejim** — `models/fire_yolov8.pt` faylini joylashtirsangiz, dastur uni ishlatadi.

### O'z modelingizni o'qitish

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="fire_dataset.yaml",   # sizning datasetingiz
    epochs=50,
    imgsz=640,
    batch=16,
)
# Natija: runs/detect/train/weights/best.pt
# Uni models/fire_yolov8.pt sifatida nusxalang
```

Ochiq fire-detection datasetlari:
- [D-Fire Dataset](https://github.com/gaiasd/DFireDataset)
- [Roboflow Fire & Smoke](https://universe.roboflow.com/-jwzpw/continuous_fire)
- [FireNet](https://github.com/OlafenwaMoses/FireNET)

---

## 🧪 Testlash

```bash
# Sintetik demo rasm yaratish
python tests/generate_samples.py

# Birlik testlari
python tests/test_detector.py
```

---

## 📊 Hodisalar jurnali formati

`snapshots/events.csv`:

| ustun | tavsif |
|-------|--------|
| `timestamp` | ISO formatdagi sana-vaqt |
| `source` | `image:fayl.jpg` / `video:...` / `webcam-stream` / `demo:...` |
| `threat_level` | XAVFSIZ / DIQQAT / XAVFLI / KRITIK |
| `fire_count` | Aniqlangan olov manbalari soni |
| `smoke_count` | Aniqlangan tutun manbalari soni |
| `max_confidence` | Eng yuqori ishonch (0..1) |
| `snapshot` | Saqlangan kadr fayli yo'li |

---

## 🛠️ Texnologiyalar

| Texnologiya | Versiya | Vazifa |
|-------------|---------|--------|
| Python | ≥ 3.10 | Asosiy dasturlash tili |
| Ultralytics YOLOv8 | ≥ 8.1 | Obyekt aniqlash neyron tarmog'i |
| OpenCV | ≥ 4.9 | Tasvir va video qayta ishlash |
| NumPy | ≥ 1.26 | Sonli hisoblar |
| PyTorch | ≥ 2.1 | Neyron tarmoq backend |
| Streamlit | ≥ 1.31 | Interaktiv veb-interfeys |
| Plotly | ≥ 5.18 | Statistik vizualizatsiya |
| Pandas | ≥ 2.1 | Ma'lumotlar tahlili |

---

## ⚠️ Cheklovlar

1. **Yorug'lik sharoiti** — juda qorong'i sahnalarda aniqlik pasayadi
2. **Olov-rangli obyektlar** — naranja libos, bog' alangasi xato signal berishi mumkin
3. **Kameraning ko'rish doirasi** — devor ortidagi yong'inlar aniqlanmaydi
4. **Termal ma'lumot yo'q** — termal kamera bilan birgalikda aniqroq

Bu cheklovlar **multimodal sintez** (kamera + IoT sensor: tutun, harorat, gaz) orqali bartaraf etilishi mumkin — bu kelajakdagi rivojlanish yo'nalishi.

---

## 📜 Litsenziya

Diplom ishi sifatida ta'lim maqsadlarida foydalanish uchun.

## 👤 Muallif

Talaba diplom loyihasi · 2026

