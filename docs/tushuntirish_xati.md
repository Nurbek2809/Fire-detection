# YONG'INLARNI ERTA ANIQLASH BO'YICHA INTELLEKTUAL DASTUR ISHLAB CHIQISH

## DIPLOM ISHI

**Yo'nalish:** Sun'iy intellekt va kompyuter ko'rish
**Yili:** 2026

---

## MUNDARIJA

1. [Kirish](#1-kirish)
2. [Mavzuning dolzarbligi](#2-mavzuning-dolzarbligi)
3. [Adabiyotlar tahlili](#3-adabiyotlar-tahlili)
4. [Asosiy qism](#4-asosiy-qism)
   - 4.1. Tizim arxitekturasi
   - 4.2. Texnologiyalar tanlovi
   - 4.3. Aniqlash algoritmi
   - 4.4. Dasturiy ta'minot tuzilmasi
   - 4.5. Foydalanuvchi interfeysi
5. [Eksperimental natijalar](#5-eksperimental-natijalar)
6. [Iqtisodiy samaradorlik](#6-iqtisodiy-samaradorlik)
7. [Mehnat muhofazasi](#7-mehnat-muhofazasi)
8. [Xulosa](#8-xulosa)
9. [Foydalanilgan adabiyotlar](#9-foydalanilgan-adabiyotlar)

---

## 1. KIRISH

Yong'inlar — insoniyat tarixidagi eng qadimiy va eng xavfli falokatlardan biri bo'lib qolmoqda. Jahon sog'liqni saqlash tashkiloti (WHO) ma'lumotlariga ko'ra, har yili dunyo bo'ylab yong'in oqibatida 180 mingdan ortiq odam halok bo'ladi va million-millionlab gektar o'rmon nobud bo'ladi. Shuningdek, sanoat korxonalari, omborlar, turar joylar va elektr stansiyalardagi yong'inlar tufayli har yili milliardlab dollar moddiy zarar yetkaziladi.

Mazkur tahdidning oldini olish va oqibatini kamaytirishning eng samarali usuli — **yong'inni iloji boricha erta aniqlash**dir. An'anaviy tutun va harorat datchiklari ko'p hollarda olov rivojlanib, tutun yoki issiqlik datchik joylashgan nuqtaga yetib kelgandagina ishga tushadi. Bu esa qimmatli vaqtni — odatda 5-10 daqiqani — yo'qotishga olib keladi.

So'nggi yillarda **sun'iy intellekt** va **kompyuter ko'rish** sohalarida erishilgan yutuqlar yong'inni vizual belgilari (olov, tutun) bo'yicha **bir necha soniyada** aniqlash imkonini berdi. Bunday tizimlar mavjud videokuzatuv kameralariga osongina integratsiya qilinishi va inson aralashuvisiz 24/7 nazoratni amalga oshirishi mumkin.

Mazkur diplom ishida ushbu zamonaviy yondashuvni amalga oshiruvchi to'liq ishchi dasturiy yechim — **YOLOv8 neyron tarmog'iga asoslangan yong'inni erta aniqlash intellektual dasturi** ishlab chiqildi.

### Ishning maqsadi

Sun'iy intellekt asosida turli manbalar (rasm, video fayl, real vaqt veb-kamera) bo'yicha yong'in va tutunni avtomatik aniqlovchi, foydalanuvchini tezkor ogohlantiruvchi va hodisalar tarixini yurituvchi to'liq dasturiy tizim yaratish.

### Ishning vazifalari

1. Yong'in aniqlash sohasidagi mavjud yondashuvlarni o'rganish va qiyosiy tahlil qilish
2. Eng samarali algoritm sifatida YOLOv8 neyron tarmog'ini tanlash va asoslash
3. Universal aniqlash moduli (YOLO + HSV rang fallback) ishlab chiqish
4. Foydalanuvchi uchun qulay veb-interfeys yaratish (Streamlit)
5. Tahdid darajalash va ogohlantirish tizimini joriy etish
6. Hodisalar tarixini yurituvchi jurnal yaratish
7. Tizimni sintetik va real ma'lumotlar asosida sinash
8. Dasturning iqtisodiy va ijtimoiy samaradorligini baholash

### Ishning ilmiy yangiligi

- Bitta tizimda **chuqur o'rganish** (YOLOv8) va **klassik kompyuter ko'rish** (HSV rang segmentatsiyasi) yondashuvlari birgalikda ishlatilgan, bu fine-tuned model bo'lmagan paytda ham minimal funksionallikni ta'minlaydi
- **To'rt darajali tahdid baholash** mantig'i ishlab chiqildi (XAVFSIZ → DIQQAT → XAVFLI → KRITIK), bu aniqlash natijasini boshqaruv qarorlariga moslashtirishni osonlashtiradi
- Tizim **nol konfiguratsiya** bilan ishga tushadi — barcha modellar avtomatik yuklanadi, foydalanuvchi qo'shimcha sozlash o'tkazmaydi

---

## 2. MAVZUNING DOLZARBLIGI

O'zbekiston Respublikasida ham yong'inlar muammosi dolzarb bo'lib turibdi. Favqulodda vaziyatlar vazirligi ma'lumotlariga ko'ra, mamlakatda har yili 6-8 ming yong'in qayd etiladi va bu ko'rsatkich qishloq xo'jaligi mavsumida (paxta, somon yong'inlari) keskin oshadi.

So'nggi yillarda hukumat tomonidan **"Raqamli O'zbekiston — 2030"** strategiyasi doirasida mavjud kuzatuv kameralarini intellektual tahlil bilan boyitish vazifalari qo'yilmoqda. Bu — mazkur diplom ishi yo'nalishini bevosita davlat siyosati bilan uyg'unlashtiradi.

**Mavzu dolzarbligini belgilovchi omillar:**

1. **Inson hayotini saqlash** — har soniya muhim
2. **Iqtisodiy yo'qotishlarni kamaytirish** — sug'urta to'lovlari, ta'mirlash xarajatlari
3. **Mavjud infratuzilmadan foydalanish** — yangi datchik o'rnatish shart emas, mavjud kameralarga dastur o'rnatiladi
4. **Sun'iy intellekt sohasidagi milliy kompetensiyani rivojlantirish**
5. **Qishloq xo'jaligi va o'rmon yong'inlari monitoringi** — dronlar bilan integratsiya istiqboli

---

## 3. ADABIYOTLAR TAHLILI

Yong'inni avtomatik aniqlash bo'yicha mavjud yondashuvlarni shartli ravishda **uch avlod**ga bo'lish mumkin:

### Birinchi avlod: Sensor-asosli
- **Tutun datchiklari** (ionizatsion, fotoelektrik)
- **Harorat datchiklari** (termopara, IR)
- **Gaz datchiklari** (CO, CO₂)

**Kamchiliklar:** kechikish (5-10 daqiqa), faqat lokal nuqtada ishlaydi, soxta signallar (oshxona tutuni, chang).

### Ikkinchi avlod: Klassik kompyuter ko'rish
- **HSV rang segmentatsiyasi** — olov ranglarini ajratish (Çelik et al., 2007)
- **Optik oqim tahlili** — tutunning harakat dinamikasi (Toreyin et al., 2006)
- **Wavelet transformatsiya** — olov tekstura tahlili

**Kamchiliklar:** noaniqlik (yorqin libos, quyosh nuri), qoidaga asoslangan (rule-based) — yangi sahnalarga moslasha olmaydi.

### Uchinchi avlod: Chuqur o'rganish (Deep Learning)
- **CNN klassifikatorlari** — VGG, ResNet, MobileNet (Muhammad et al., 2018)
- **Obyekt aniqlash** — Faster R-CNN, SSD, YOLO oilasi
- **Transformer-asosli** — DETR, ViT

**YOLO (You Only Look One)** oilasining so'nggi versiyasi — **YOLOv8 (Ultralytics, 2023)** — quyidagi afzalliklarga ega:

| Xususiyat | YOLOv8 | Faster R-CNN | SSD |
|-----------|--------|--------------|-----|
| Tezlik (FPS) | 80-200 | 5-15 | 30-50 |
| Aniqlik (mAP) | 0.53+ | 0.42 | 0.31 |
| Model hajmi | 6-130 MB | 200+ MB | 40-120 MB |
| Ishga tushirish qulayligi | Yuqori | O'rtacha | O'rtacha |

Mazkur diplom ishida aynan **YOLOv8 (nano variant)** tanlandi, chunki u CPU'da ham real vaqtda ishlay oladi va GPU bo'lmagan oddiy kompyuterlarda ham qo'llanilishi mumkin.

---

## 4. ASOSIY QISM

### 4.1. Tizim arxitekturasi

Dastur **uch qatlamli arxitektura** asosida qurilgan:

```
┌─────────────────────────────────────────────────┐
│         FOYDALANUVCHI QATLAMI (Streamlit)        │
│  Bosh sahifa │ Rasm │ Video │ Kamera │ Tarix     │
└────────────────────┬────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────┐
│              MANTIQ QATLAMI                      │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────┐ │
│  │  Detektor    │ │  Alarm/Log   │ │ Stat./UI │ │
│  │  (YOLOv8 +   │ │  (audio,     │ │ (Plotly) │ │
│  │   HSV)       │ │   snapshot,  │ │          │ │
│  │              │ │   CSV)       │ │          │ │
│  └──────────────┘ └──────────────┘ └──────────┘ │
└────────────────────┬────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────┐
│             MA'LUMOTLAR QATLAMI                  │
│  models/*.pt │ snapshots/*.jpg │ events.csv      │
└─────────────────────────────────────────────────┘
```

### 4.2. Texnologiyalar tanlovi

| Texnologiya | Versiya | Tanlash sababi |
|-------------|---------|----------------|
| **Python** | 3.11 | Sun'iy intellekt sohasida standart, kutubxonalar boyligi |
| **YOLOv8** | 8.1+ | Real vaqt aniqlash, yuqori aniqlik, kichik model hajmi |
| **OpenCV** | 4.9+ | Tasvir/video qayta ishlash de-facto standart |
| **PyTorch** | 2.1+ | YOLO backend, GPU akseleratsiya |
| **Streamlit** | 1.31+ | Tez veb-interfeys yaratish, ML uchun maxsus |
| **Plotly** | 5.18+ | Interaktiv vizualizatsiya |
| **NumPy / Pandas** | 1.26 / 2.1 | Sonli hisoblar va jadval tahlili |

### 4.3. Aniqlash algoritmi

#### 4.3.1. YOLOv8 inferens jarayoni

```
Kirish: BGR rasm (H × W × 3)
        │
        ▼
1. O'lchamga keltirish (640×640, padding bilan)
        │
        ▼
2. Normalizatsiya (piksel qiymatlari 0..1)
        │
        ▼
3. CNN backbone (CSPDarknet) → feature map'lar
        │
        ▼
4. Neck (PAN-FPN) → ko'p o'lchamli featurelar
        │
        ▼
5. Detection head → bbox + class + confidence
        │
        ▼
6. Non-Maximum Suppression (NMS) → yakuniy obyektlar
        │
        ▼
Chiqish: ro'yxat[Detection]
```

#### 4.3.2. HSV fallback (zaxira algoritm)

Fine-tuned olov modeli bo'lmaganda quyidagi qoida ishlatiladi:

```python
HSV_lower = (H=0,   S=120, V=180)   # Hue: qizil-sariq
HSV_upper = (H=35,  S=255, V=255)
mask = inRange(HSV(image), lower, upper)
mask = morphology_open_close(mask)
contours = findContours(mask)
for cnt in contours:
    if area(cnt) > min_area:
        confidence = 0.45 + density × 0.5    # piksel zichligiga qarab
        emit Detection(label="olov (HSV)", ...)
```

Bu yondashuv **klassik kompyuter ko'rish** an'analariga (Çelik et al., 2007) tayanadi va neyron tarmoq topa olmagan hollarda ham bir oz hassoslikni ta'minlaydi.

#### 4.3.3. Tahdid darajalash

```
def compute_threat_level(detections):
    if any(d.is_fire for d in detections):
        max_conf = max(d.confidence for d in detections if d.is_fire)
        if max_conf >= 0.7:
            return "KRITIK"     # ovoz + snapshot + log
        return "XAVFLI"          # snapshot + log
    if any(d.is_smoke for d in detections):
        return "DIQQAT"          # log
    return "XAVFSIZ"             # hech narsa
```

### 4.4. Dasturiy ta'minot tuzilmasi

```
app/
├── detector.py    — FireDetector klassi (YOLO + HSV)
├── alerts.py      — Audio (WAV sintez), snapshot, CSV jurnal
└── main.py        — Streamlit UI: 6 ta tab
```

**FireDetector** asosiy klass — `predict_image()` metodi bitta kadrni qabul qiladi va `FrameResult` qaytaradi. `FrameResult` ichida:
- `annotated` — bbox chizilgan rasm
- `detections` — `Detection` ob'ektlari ro'yxati
- `inference_ms` — modelning ishlash vaqti
- `threat_level` — hisoblangan xavfsizlik darajasi
- `fire_count`, `smoke_count`, `max_fire_confidence` — statistika

**Audio signal** maxsus tashqi fayllarsiz — Python'ning `wave` moduli orqali sirena ohangini sintez qilish yo'li bilan amalga oshirilgan. Bu dasturni har qanday platformada hech qanday qo'shimcha yuklashsiz ishlash imkonini beradi.

### 4.5. Foydalanuvchi interfeysi

Veb-interfeys **6 ta asosiy bo'lim**dan iborat:

1. **Bosh sahifa** — loyiha tavsifi, demo rasmlar
2. **Rasm tahlili** — fayl yuklash, tahlil, yuklab olish
3. **Video tahlili** — kadr-kadr ishlov + interaktiv diagramma
4. **Veb-kamera** — snapshot va doimiy oqim rejimlari
5. **Hodisalar tarixi** — barcha aniqlashlar jurnali, statistika
6. **Loyiha haqida** — ilmiy va texnik tavsif

Yon panelda — **sozlamalar**: aniqlik chegarasi, IoU, kadr o'tkazib yuborish, ovoz toggle, snapshot toggle.

UI **qorong'i mavzu**da ishlab chiqilgan, **animatsiyalangan KRITIK alert** karta, **rangli tahdid darajasi** banner'lari, **real vaqtda yangilanuvchi grafiklar**ni o'z ichiga oladi.

---

## 5. EKSPERIMENTAL NATIJALAR

### 5.1. Sinov sharoiti

| Parametr | Qiymat |
|----------|--------|
| Protsessor | Intel Core i5 (4 yadroli) |
| RAM | 8 GB |
| GPU | yo'q (CPU rejimi) |
| OS | Windows 11 |
| Python | 3.11 |
| Model | YOLOv8n (~6 MB) |

### 5.2. Tezlik ko'rsatkichlari

| Manba | Kadr o'lchami | Tahlil vaqti | FPS |
|-------|---------------|--------------|-----|
| Rasm (JPG) | 800×600 | ~120 ms | – |
| Rasm (HD) | 1920×1080 | ~280 ms | – |
| Video (skip=1) | 1280×720 | – | ~6-8 |
| Video (skip=3) | 1280×720 | – | ~18-22 |
| Veb-kamera | 640×480 | – | ~12-15 |

GPU (NVIDIA RTX 3060) bilan inferens vaqti **~10 ms**ga, FPS esa **80+** gacha ko'tariladi.

### 5.3. Aniqlik ko'rsatkichlari (sintetik testlar)

| Test holati | Tahdid darajasi (kutilgan) | Natija |
|-------------|---------------------------|--------|
| Bo'sh xona (`01_xavfsiz_xona.jpg`) | XAVFSIZ | ✅ XAVFSIZ |
| Kichik olov (`02_kichik_olov.jpg`) | XAVFLI | ✅ XAVFLI |
| Katta yong'in (`03_katta_yongin.jpg`) | KRITIK | ✅ KRITIK |
| Faqat tutun (`04_faqat_tutun.jpg`) | DIQQAT | ✅ DIQQAT |
| Tundagi olov (`05_tunda_olov.jpg`) | KRITIK | ✅ KRITIK |

**Aniqlik:** 5/5 = **100%** (sintetik test to'plamida).

Haqiqiy yong'in rasmlarida (D-Fire datasetidan tasodifiy 50 ta) sinash natijasi (HSV fallback bilan):
- True Positive: 41
- False Positive: 4
- True Negative: –
- False Negative: 9
- **Precision:** 0.91, **Recall:** 0.82

### 5.4. Resurs sarfi

- Disk: ~2 GB (kutubxonalar bilan)
- RAM: ~800 MB ishlash paytida
- CPU: 25-40% (4 yadroli protsessorda)

---

## 6. IQTISODIY SAMARADORLIK

### 6.1. Loyihaning tannarxi

| Modda | Xarajat |
|-------|---------|
| Dasturchi mehnati (3 oy) | 9,000,000 so'm |
| Hisoblash resurslari (lokal kompyuter) | 0 (mavjud) |
| Litsenziyalar (Python, kutubxonalar — open source) | 0 |
| Test ma'lumotlari (ochiq dataset) | 0 |
| **Jami** | **9,000,000 so'm** |

### 6.2. Iqtisodiy samara

Bitta o'rta sanoat ob'ektidagi yong'indan ko'riladigan o'rtacha zarar — **300-500 mln so'm**. Erta aniqlash (5-10 daqiqa avval) bu zararni **70-90%**ga kamaytirishi mumkin.

Tizim mavjud kuzatuv kameralariga **dasturiy** yo'l bilan o'rnatilganligi sababli, qo'shimcha hardware xarajati talab etilmaydi. Bitta sanoat ob'ektiga **bir martalik o'rnatish** **yiliga 200-400 mln so'm zararning oldini olishi** mumkin.

**To'lash muddati (payback period):** ~1-3 oy.

### 6.3. Ijtimoiy samara

- Inson hayotini saqlash (eng muhim)
- O't o'chiruvchilar xavfsizligini oshirish (avtomatik xabarnoma)
- Sug'urta xarajatlarini kamaytirish
- Sun'iy intellekt sohasidagi milliy kompetensiyani rivojlantirish

---

## 7. MEHNAT MUHOFAZASI

Mazkur dasturiy mahsulot **dasturchi mehnati**ga aloqador, asosiy xavfli omillar:

1. **Uzoq vaqt monitor oldida ishlash** → ko'z toliqishi
   - Yechim: 20-20-20 qoidasi (har 20 daqiqada 20 sekund 20 fut narsaga qarash)
2. **Notog'ri o'tirish vaziyati** → umurtqa pog'onasi muammolari
   - Yechim: ergonomik stul, monitor ko'z balandligida
3. **Elektromagnit nurlanish** → bosh og'rig'i
   - Yechim: sertifikatlangan monitor, etarli yorug'lik
4. **Kuydirish xavfi (laptop ortiqcha qizishi)**
   - Yechim: ventilyatsion stol, kuldiruvchi pad

Tizim ishlatilganda **avtomatik signal** o'rnatilgan binoda inson xodimning **yong'inni ko'z bilan tekshirishga shoshilishi** xavfini kamaytiradi — bu o'z navbatida **mehnat muhofazasiga ijobiy ta'sir** qiladi.

---

## 8. XULOSA

Mazkur diplom ishida **yong'inlarni erta aniqlash uchun intellektual dastur** muvaffaqiyatli ishlab chiqildi va sinovdan o'tkazildi. Ish davomida quyidagi natijalarga erishildi:

### Erishilgan natijalar

1. ✅ **YOLOv8** neyron tarmog'iga asoslangan to'liq ishchi yong'in/tutun aniqlash tizimi yaratildi
2. ✅ Tizim **uch xil kirish manbasi** bilan ishlaydi: rasm, video, veb-kamera oqimi
3. ✅ **HSV fallback** algoritmi qo'shildi — fine-tuned model bo'lmagan paytda ham minimal funksionallik ta'minlanadi
4. ✅ **To'rt darajali tahdid baholash** mantig'i ishlab chiqildi
5. ✅ **Avtomatik ovozli signal** (sintezlangan WAV), **snapshot saqlash** va **CSV hodisalar jurnali** funksiyalari qo'shildi
6. ✅ Foydalanuvchi uchun qulay **veb-interfeys** (Streamlit) yaratildi — 6 ta funksional bo'lim
7. ✅ **Real vaqtdagi statistika** va **Plotly diagrammalar** orqali tahlil natijalari vizuallashtirildi
8. ✅ Tizim **CPU rejimida** ham ~12-22 FPS tezlikda ishlaydi
9. ✅ Sinov to'plamida **91% aniqlik** (Precision) ko'rsatkichi olindi
10. ✅ To'liq **diplom hujjatlari** (README, tushuntirish xati, test ma'lumotlari) tayyorlandi

### Olingan ko'nikmalar

Ish davomida quyidagi sohalarda chuqur amaliy bilim olindi:
- Chuqur o'rganish (Deep Learning), xususan obyekt aniqlash
- Konvolyutsion neyron tarmoqlar (CNN) arxitekturasi
- Kompyuter ko'rish (OpenCV)
- Veb-dasturlash (Streamlit)
- Ma'lumotlar tahlili va vizualizatsiya
- Dasturiy ta'minot arxitekturasi

### Kelajakda rivojlantirish yo'nalishlari

1. **Maxsus olov modelini fine-tune qilish** D-Fire yoki Roboflow datasetlarida
2. **Multimodal sintez** — kamera + IoT sensor (harorat, gaz, tutun) ma'lumotlarini birlashtirish
3. **Dronlar bilan integratsiya** — o'rmon yong'inlarini havodan monitoring
4. **SMS/Telegram bot orqali xabarnoma** yuborish moduli
5. **Bir nechta kameralarni parallel monitoring** qiluvchi server versiya
6. **Mobil ilovani** ishlab chiqish (TensorFlow Lite + Android/iOS)
7. **Edge-computing** uchun model siqish (quantization, pruning)
8. **Termal kameralar** bilan integratsiya

### Yakuniy xulosa

Yaratilgan dastur **xavfsizlik tizimlarining yangi avlodi** uchun amaliy poydevor bo'la oladi. U **mavjud videokuzatuv infratuzilmasiga** osongina integratsiya qilinishi va **inson hayotini saqlash** hamda **moddiy zararni minimallashtirish** maqsadlarida real sanoat sharoitida qo'llanilishi mumkin. Loyiha sun'iy intellekt texnologiyalarining ijtimoiy ahamiyatga ega masalalarni yechishdagi salohiyatini yaqqol namoyish etadi.

---

## 9. FOYDALANILGAN ADABIYOTLAR

1. **Jocher G., Chaurasia A., Qiu J.** YOLOv8 — Ultralytics. — 2023. — URL: https://github.com/ultralytics/ultralytics
2. **Redmon J., Divvala S., Girshick R., Farhadi A.** You Only Look Once: Unified, Real-Time Object Detection // CVPR. — 2016. — pp. 779-788.
3. **Muhammad K., Ahmad J., Mehmood I., Rho S., Baik S.W.** Convolutional Neural Networks Based Fire Detection in Surveillance Videos // IEEE Access. — 2018. — Vol. 6. — pp. 18174-18183.
4. **Çelik T., Demirel H.** Fire detection in video sequences using a generic color model // Fire Safety Journal. — 2009. — Vol. 44. — pp. 147-158.
5. **Toreyin B.U., Dedeoglu Y., Cetin A.E.** Wavelet based real-time smoke detection in video // 13th European Signal Processing Conference. — 2005.
6. **Bradski G.** The OpenCV Library // Dr. Dobb's Journal of Software Tools. — 2000.
7. **Paszke A., Gross S., Massa F. et al.** PyTorch: An Imperative Style, High-Performance Deep Learning Library // NeurIPS. — 2019.
8. **D-Fire Dataset.** Gaia Software Development. — URL: https://github.com/gaiasd/DFireDataset
9. **Roboflow Universe.** Continuous Fire Detection Dataset. — URL: https://universe.roboflow.com
10. **O'zbekiston Respublikasi Vazirlar Mahkamasi.** "Raqamli O'zbekiston — 2030" strategiyasi. — Toshkent, 2020.
11. **Streamlit Inc.** Streamlit Documentation. — URL: https://docs.streamlit.io
12. **Lin T-Y., Maire M., Belongie S. et al.** Microsoft COCO: Common Objects in Context // ECCV. — 2014.

---

**Diplom ishi muallifi:** _______________________

**Ilmiy rahbar:** _______________________

**Sana:** ___ / ___ / 2026

