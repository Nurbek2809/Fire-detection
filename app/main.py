"""
Yong'inlarni erta aniqlash bo'yicha intellektual dastur — Streamlit interfeysi.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.detector import (  # noqa: E402
    FireDetector,
    FrameResult,
    DEFAULT_MODEL,
    download_model_from_url,
    try_download_known_models,
)
from app.alerts import (  # noqa: E402
    alarm_audio_html,
    append_event,
    read_events,
    save_snapshot,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


# ============================================================ page setup

st.set_page_config(
    page_title="FireGuard AI · Yong'inni erta aniqlash",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Yong'in mavzusiga mos rang palitrasi:
#   Asosiy:  #FF6B35 (alanga sariq-qizil)
#   To'q:    #C1121F (qizil)
#   Sariq:   #F7B538 (sham nuri)
#   Yashil:  #06A77D (xavfsiz)
#   Fon:     #0B0E14 (chuqur qora-ko'k)
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* Faqat asosiy matn elementlariga shrift — Material Symbols icon shriftiga tegmaslik uchun */
html, body, .stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp label, .stApp button, .stMarkdown, .stMarkdown * {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Material icon shriftini buzmaslik */
.material-symbols-outlined, .material-symbols-rounded, .material-symbols-sharp,
[class*="material-symbols"], [class*="material-icons"],
span[data-testid="stIconMaterial"], span[data-testid="stIcon"] {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important;
    font-feature-settings: 'liga';
}

.stApp {
    background:
        radial-gradient(ellipse at top right, rgba(255,107,53,0.08) 0%, transparent 50%),
        radial-gradient(ellipse at bottom left, rgba(193,18,31,0.06) 0%, transparent 50%),
        #0B0E14;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F1419 0%, #0B0E14 100%);
    border-right: 1px solid #1f2937;
}

/* HERO */
.hero {
    background: linear-gradient(135deg, rgba(255,107,53,0.15) 0%, rgba(193,18,31,0.10) 100%);
    border: 1px solid rgba(255,107,53,0.25);
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "";
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(255,107,53,0.18) 0%, transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    margin: 0 0 8px 0 !important;
    background: linear-gradient(90deg, #FF6B35, #F7B538);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.5px;
}
.hero .subtitle {
    color: #9CA3AF;
    font-size: 1.05rem;
    margin: 0;
}
.hero .badges {
    margin-top: 14px;
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.hero .badge {
    background: rgba(255,107,53,0.12);
    color: #FFB088;
    border: 1px solid rgba(255,107,53,0.3);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}

/* Kartochkalar */
.metric-card {
    background: linear-gradient(145deg, #141921 0%, #1A2030 100%);
    padding: 18px 20px;
    border-radius: 14px;
    border: 1px solid #1f2937;
    height: 100%;
    transition: all 0.2s ease;
    position: relative;
    overflow: hidden;
}
.metric-card:hover {
    border-color: rgba(255,107,53,0.4);
    transform: translateY(-2px);
}
.metric-card.fire   {border-left: 3px solid #FF6B35;}
.metric-card.smoke  {border-left: 3px solid #9CA3AF;}
.metric-card.conf   {border-left: 3px solid #F7B538;}
.metric-card.speed  {border-left: 3px solid #06A77D;}
.metric-card .label {
    color: #6B7280;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    font-weight: 600;
    margin: 0 0 8px 0;
}
.metric-card .value {
    color: #F3F4F6;
    font-size: 2rem;
    font-weight: 800;
    line-height: 1;
    margin: 0;
}
.metric-card .unit {
    color: #6B7280;
    font-size: 0.85rem;
    font-weight: 500;
    margin-left: 4px;
}

/* Tahdid darajasi banner */
.threat-banner {
    padding: 18px 24px;
    border-radius: 14px;
    font-weight: 700;
    text-align: center;
    font-size: 1.1rem;
    margin: 14px 0;
    position: relative;
    overflow: hidden;
    letter-spacing: 0.3px;
}
.threat-banner .icon {
    font-size: 1.6rem;
    margin-right: 10px;
    vertical-align: middle;
}
.threat-banner.kritik {
    background: linear-gradient(135deg, #C1121F 0%, #FF6B35 100%);
    color: white;
    box-shadow: 0 0 30px rgba(193,18,31,0.5);
    animation: criticalPulse 1.2s infinite;
}
.threat-banner.xavfli {
    background: linear-gradient(135deg, #B45309 0%, #F7B538 100%);
    color: white;
    box-shadow: 0 0 20px rgba(247,181,56,0.3);
}
.threat-banner.diqqat {
    background: linear-gradient(135deg, #57534E 0%, #A8A29E 100%);
    color: white;
}
.threat-banner.xavfsiz {
    background: linear-gradient(135deg, #065F46 0%, #06A77D 100%);
    color: white;
}
@keyframes criticalPulse {
    0%   {box-shadow: 0 0 0 0 rgba(255,107,53,0.7);}
    70%  {box-shadow: 0 0 0 22px rgba(255,107,53,0);}
    100% {box-shadow: 0 0 0 0 rgba(255,107,53,0);}
}

/* Tab styling — minimal, clean */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: transparent;
    padding: 4px;
    border-radius: 12px;
    border-bottom: 1px solid #1f2937;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 12px 18px;
    color: #9CA3AF;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.2s;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #F3F4F6;
}
.stTabs [aria-selected="true"] {
    background: transparent !important;
    border-bottom: 2px solid #FF6B35 !important;
    color: #FF6B35 !important;
}

/* Buttonlar */
.stButton > button {
    background: linear-gradient(135deg, #FF6B35 0%, #C1121F 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 600;
    transition: all 0.2s;
}
.stButton > button:hover:not([disabled]) {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(255,107,53,0.4);
}
.stButton > button[disabled] {
    background: #1A2030;
    color: #4B5563;
    cursor: not-allowed;
    opacity: 0.6;
}
.stButton > button[kind="secondary"] {
    background: #1A2030;
    border: 1px solid #2D3748;
    color: #E8EDF3;
}
.stButton > button[kind="secondary"]:hover:not([disabled]) {
    background: #2D3748;
    border-color: #FF6B35;
}

/* Stop tugmasi maxsus rang */
button[data-testid="baseButton-secondary"][title="stop"] {
    background: linear-gradient(135deg, #57534E 0%, #292524 100%) !important;
}

/* File uploader — minimal (overlap bo'lmasligi uchun custom padding qo'ymaymiz) */
[data-testid="stFileUploader"] section {
    background: #141921;
    border: 1px dashed #2D3748;
    border-radius: 12px;
}
[data-testid="stFileUploader"] section button {
    background: linear-gradient(135deg, #FF6B35 0%, #C1121F 100%) !important;
    color: white !important;
    border: none !important;
}

/* Section titlelari */
.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #F3F4F6;
    margin: 16px 0 12px 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-title::before {
    content: "";
    width: 4px;
    height: 20px;
    background: linear-gradient(180deg, #FF6B35, #C1121F);
    border-radius: 2px;
}

/* Info kartochkasi */
.info-card {
    background: #141921;
    border: 1px solid #1f2937;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
}

/* Status indikatorlari */
.status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}
.status-dot.green {background: #06A77D; box-shadow: 0 0 8px rgba(6,167,125,0.6);}
.status-dot.red {background: #C1121F; box-shadow: 0 0 8px rgba(193,18,31,0.6);}
.status-dot.yellow {background: #F7B538; box-shadow: 0 0 8px rgba(247,181,56,0.6);}

/* Detection list */
.detection-row {
    background: #141921;
    border-left: 3px solid #FF6B35;
    padding: 12px 16px;
    border-radius: 8px;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.detection-row .label {color: #F3F4F6; font-weight: 600;}
.detection-row .conf {color: #FF6B35; font-weight: 700;}

/* Plotly container darker */
[data-testid="stPlotlyChart"] {
    background: #141921;
    border-radius: 12px;
    padding: 8px;
    border: 1px solid #1f2937;
}

/* Muted text */
.muted {color: #6B7280; font-size: 0.85rem;}

/* Footer */
.app-footer {
    text-align: center;
    color: #4B5563;
    font-size: 0.8rem;
    padding: 24px 0 12px 0;
    border-top: 1px solid #1f2937;
    margin-top: 32px;
}

/* Live indicator (oqim ishlayotganini ko'rsatish) */
.live-indicator {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(193,18,31,0.15);
    border: 1px solid rgba(193,18,31,0.4);
    color: #FF6B35;
    padding: 6px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.live-indicator::before {
    content: "";
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #C1121F;
    animation: livePulse 1s infinite;
}
@keyframes livePulse {
    0%, 100% {opacity: 1; box-shadow: 0 0 0 0 rgba(193,18,31,0.7);}
    50% {opacity: 0.5; box-shadow: 0 0 0 8px rgba(193,18,31,0);}
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================ session state

def _init_state() -> None:
    defaults = {
        "confidence": 0.30,
        "iou": 0.45,
        "frame_skip": 5,           # tezroq video uchun yangidan default
        "video_imgsz": 480,        # 640 dan 480 ga — ~2x tezroq
        "alert_sound": True,
        "auto_save_snapshots": True,
        "model_path_used": None,
        "video_running": False,
        "webcam_running": False,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


_init_state()


# ============================================================ helpers

@st.cache_resource(show_spinner="Modelni yuklamoqdaman...")
def load_detector(model_path: str | None, conf: float, iou: float) -> FireDetector:
    # Faqat YOLO model — HSV ham, boshqa COCO obyektlar ham yo'q.
    return FireDetector(
        model_path=model_path,
        confidence=conf,
        iou=iou,
        show_other_objects=False,
        use_hsv_fallback=False,
    )


def get_detector() -> FireDetector:
    det = load_detector(
        str(DEFAULT_MODEL) if DEFAULT_MODEL.exists() else None,
        st.session_state.confidence,
        st.session_state.iou,
    )
    st.session_state.model_path_used = str(det.model_path)
    return det


def threat_banner(level: str) -> str:
    cfg = {
        "KRITIK":  ("kritik",  "🚨", "KRITIK XAVF — YONG'IN ANIQLANDI"),
        "XAVFLI":  ("xavfli",  "🔥", "XAVFLI — Olov belgilari aniqlandi"),
        "DIQQAT":  ("diqqat",  "💨", "DIQQAT — Tutun belgilari mavjud"),
        "XAVFSIZ": ("xavfsiz", "✅", "XAVFSIZ — Yong'in belgilari yo'q"),
    }
    cls, icon, text = cfg.get(level, cfg["XAVFSIZ"])
    return f'<div class="threat-banner {cls}"><span class="icon">{icon}</span>{text}</div>'


def metric_card(label: str, value: str, kind: str = "fire", unit: str = "") -> str:
    unit_html = f'<span class="unit">{unit}</span>' if unit else ""
    return (
        f'<div class="metric-card {kind}">'
        f'<p class="label">{label}</p>'
        f'<p class="value">{value}{unit_html}</p>'
        f'</div>'
    )


def show_metrics(result: FrameResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("Olov manbalari", str(result.fire_count), "fire"),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Tutun manbalari", str(result.smoke_count), "smoke"),
                    unsafe_allow_html=True)
    with c3:
        conf_val = f"{result.max_fire_confidence * 100:.0f}"
        st.markdown(metric_card("Eng yuqori ishonch", conf_val, "conf", unit="%"),
                    unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("Tahlil vaqti", f"{result.inference_ms:.0f}", "speed", unit="ms"),
                    unsafe_allow_html=True)


def handle_event(result: FrameResult, source: str, frame_bgr: np.ndarray) -> None:
    if result.threat_level in ("KRITIK", "XAVFLI", "DIQQAT"):
        snapshot_path = None
        if st.session_state.auto_save_snapshots:
            snapshot_path = str(save_snapshot(frame_bgr, prefix=result.threat_level.lower()))
        append_event(
            threat_level=result.threat_level,
            fire_count=result.fire_count,
            smoke_count=result.smoke_count,
            confidence=result.max_fire_confidence,
            snapshot_path=snapshot_path,
            source=source,
        )


def detection_list(result: FrameResult) -> None:
    if not result.detections:
        st.markdown('<p class="muted">Aniqlangan obyektlar yo\'q.</p>', unsafe_allow_html=True)
        return
    for d in result.detections:
        kind = "🔥" if d.is_fire else ("💨" if d.is_smoke else "📦")
        st.markdown(
            f'<div class="detection-row">'
            f'<span class="label">{kind} {d.label}</span>'
            f'<span class="conf">{d.confidence * 100:.1f}%</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ============================================================ sidebar

with st.sidebar:
    st.markdown(
        '<div style="padding:14px 4px 18px 4px;">'
        '<div style="font-size:1.4rem;font-weight:800;background:linear-gradient(90deg,#FF6B35,#F7B538);'
        '-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">'
        '🔥 FireGuard AI</div>'
        '<div class="muted">Yong\'inni erta aniqlash tizimi</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Aniqlash sozlamalari</div>', unsafe_allow_html=True)
    st.session_state.confidence = st.slider(
        "Aniqlik chegarasi", 0.10, 0.95, st.session_state.confidence, 0.05,
        help="Past qiymat — ko'proq aniqlash, lekin xato signal ham ko'p.",
    )
    st.session_state.iou = st.slider(
        "IoU chegarasi", 0.10, 0.90, st.session_state.iou, 0.05,
    )
    st.session_state.frame_skip = st.slider(
        "Video kadr o'tkazib yuborish", 1, 15, st.session_state.frame_skip,
        help="Yuqoriroq qiymat = tezroq tahlil. 5 = har 5-kadrni tahlil qiladi.",
    )
    st.session_state.video_imgsz = st.select_slider(
        "Video tahlil sifati",
        options=[320, 416, 480, 640],
        value=st.session_state.video_imgsz,
        help="320 = eng tez, 640 = eng aniq. 480 — muvozanat.",
    )

    st.markdown('<div class="section-title">Ogohlantirish</div>', unsafe_allow_html=True)
    st.session_state.alert_sound = st.toggle("Ovozli signal", st.session_state.alert_sound)
    st.session_state.auto_save_snapshots = st.toggle(
        "Avto snapshot saqlash", st.session_state.auto_save_snapshots,
    )

    st.markdown('<div class="section-title">Model holati</div>', unsafe_allow_html=True)
    if DEFAULT_MODEL.exists():
        size_mb = DEFAULT_MODEL.stat().st_size / 1024 / 1024
        st.markdown(
            f'<div class="info-card">'
            f'<div><span class="status-dot green"></span><b>Maxsus olov modeli faol</b></div>'
            f'<div class="muted" style="margin-top:4px;">{DEFAULT_MODEL.name} · {size_mb:.1f} MB</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="info-card">'
            '<div><span class="status-dot yellow"></span><b>Maxsus model yo\'q</b></div>'
            '<div class="muted" style="margin-top:4px;">Pastdagi tugmadan yuklab oling.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Expander label oddiy (Streamlit'ning o'z chevron'i bilan to'qnashmasin)
    with st.expander("Olov modelini yuklab olish", expanded=not DEFAULT_MODEL.exists()):
        st.markdown(
            '<p class="muted" style="margin-top:0;">Tekshirilgan ochiq manbadan haqiqiy '
            'fire-detection modelini avtomatik yuklab olish.</p>',
            unsafe_allow_html=True,
        )
        if st.button("Avtomatik yuklab olish", use_container_width=True, key="auto_dl"):
            progress = st.progress(0.0, text="Yuklab olinmoqda...")

            def _cb(pct: float) -> None:
                progress.progress(pct, text=f"Yuklab olinmoqda... {int(pct * 100)}%")

            ok, msg = try_download_known_models(progress_callback=_cb)
            progress.empty()
            if ok:
                st.success(msg)
                load_detector.clear()
                time.sleep(1)
                st.rerun()
            else:
                st.error(msg)

        st.markdown('<p class="muted" style="margin-top:14px;">Yoki o\'z URL\'ingizni kiriting:</p>',
                    unsafe_allow_html=True)
        custom_url = st.text_input("URL", placeholder="https://.../best.pt",
                                   key="custom_url", label_visibility="collapsed")
        if st.button("URL'dan yuklab olish", use_container_width=True, key="url_dl"):
            if custom_url:
                progress = st.progress(0.0, text="Yuklab olinmoqda...")
                ok, msg = download_model_from_url(
                    custom_url, progress_callback=lambda p: progress.progress(p),
                )
                progress.empty()
                (st.success if ok else st.error)(msg)
                if ok:
                    load_detector.clear()
                    time.sleep(1)
                    st.rerun()
            else:
                st.warning("URL kiriting")

        st.markdown(
            '<p class="muted" style="margin-top:10px;">Qo\'lda joylashtirish: '
            '<code>models/fire_yolov8.pt</code></p>',
            unsafe_allow_html=True,
        )

    if st.button("Modelni qayta yuklash", use_container_width=True, key="reload_model"):
        load_detector.clear()
        st.success("Model keshi tozalandi.")
        st.rerun()

    st.markdown(
        '<div class="app-footer">Diplom ishi · 2026<br>Sun\'iy intellekt yo\'nalishi</div>',
        unsafe_allow_html=True,
    )


# ============================================================ HERO

st.markdown(
    '<div class="hero">'
    '<h1>🔥 FireGuard AI</h1>'
    '<p class="subtitle">Yong\'inlarni erta aniqlash bo\'yicha intellektual dastur · '
    'YOLOv8 neyron tarmog\'i</p>'
    '<div class="badges">'
    '<span class="badge">Real vaqt</span>'
    '<span class="badge">Rasm · Video · Kamera</span>'
    '<span class="badge">Avto ogohlantirish</span>'
    '<span class="badge">Hodisalar jurnali</span>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)


tab_home, tab_image, tab_video, tab_webcam, tab_history, tab_about = st.tabs([
    "🏠  Bosh sahifa",
    "🖼  Rasm",
    "🎬  Video",
    "📹  Kamera",
    "📊  Tarix",
    "📖  Loyiha",
])


# ---------------------------------------------------------------- HOME

with tab_home:
    col_a, col_b = st.columns([1.6, 1])

    with col_a:
        st.markdown('<div class="section-title">Loyiha haqida</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-card">
            <p>Mazkur dastur sun'iy intellekt yordamida <b>yong'inni dastlabki bosqichida</b>
            avtomatik aniqlovchi va xavfsizlik xizmatlarini tezkor ogohlantiruvchi tizimdir.</p>

            <p><b>Asosiy imkoniyatlar:</b></p>
            <ul style="margin:0;padding-left:20px;color:#9CA3AF;">
              <li>Rasm bo'yicha aniq tahlil</li>
              <li>Video kadr-kadr monitoring</li>
              <li>Veb-kameradan real vaqt rejimi</li>
              <li>Sezilgan paytda darhol ovozli signal</li>
              <li>Avtomatik snapshot va CSV jurnal</li>
              <li>Statistik tahlil va vizualizatsiya</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-title">Texnologiyalar</div>', unsafe_allow_html=True)
        tech_html = """
        <div class="info-card">
            <table style="width:100%; color:#D1D5DB;">
                <tr><td><b>YOLOv8</b></td><td class="muted">Real vaqt obyekt aniqlash neyron tarmog'i</td></tr>
                <tr><td><b>OpenCV</b></td><td class="muted">Tasvirni qayta ishlash</td></tr>
                <tr><td><b>PyTorch</b></td><td class="muted">Neyron tarmoq backend</td></tr>
                <tr><td><b>Streamlit</b></td><td class="muted">Interaktiv veb-interfeys</td></tr>
                <tr><td><b>Plotly</b></td><td class="muted">Statistik vizualizatsiya</td></tr>
            </table>
        </div>
        """
        st.markdown(tech_html, unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="section-title">Tahdid darajalari</div>', unsafe_allow_html=True)
        st.markdown(threat_banner("XAVFSIZ"), unsafe_allow_html=True)
        st.markdown(threat_banner("DIQQAT"), unsafe_allow_html=True)
        st.markdown(threat_banner("XAVFLI"), unsafe_allow_html=True)
        st.markdown(threat_banner("KRITIK"), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Tezkor demo</div>', unsafe_allow_html=True)
    sample_files = sorted(SAMPLES_DIR.glob("*.jpg")) + sorted(SAMPLES_DIR.glob("*.png"))
    if sample_files:
        c1, c2 = st.columns([3, 1])
        with c1:
            pick = st.selectbox(
                "Namuna rasmni tanlang",
                options=[p.name for p in sample_files],
                label_visibility="collapsed",
            )
        with c2:
            run = st.button("Tahlil qilish", type="primary", use_container_width=True,
                            key="demo_run")

        if run:
            img_path = SAMPLES_DIR / pick
            img = cv2.imread(str(img_path))
            with st.spinner("Tahlil qilinmoqda..."):
                detector = get_detector()
                result = detector.predict_image(img)
            handle_event(result, source=f"demo:{pick}", frame_bgr=result.annotated)

            st.markdown(threat_banner(result.threat_level), unsafe_allow_html=True)
            if result.has_fire and st.session_state.alert_sound:
                st.markdown(alarm_audio_html(), unsafe_allow_html=True)

            show_metrics(result)
            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown('<p class="muted">Asl rasm</p>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
            with cc2:
                st.markdown('<p class="muted">Aniqlangan obyektlar</p>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
    else:
        st.info("`data/samples/` jildiga namuna rasmlar joylashtiring.")


# ---------------------------------------------------------------- IMAGE

with tab_image:
    st.markdown('<div class="section-title">Rasm tahlili</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Rasmni yuklang", type=["jpg", "jpeg", "png", "bmp"],
        label_visibility="collapsed", key="img_upload",
    )
    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            st.error("Rasmni o'qib bo'lmadi.")
        else:
            with st.spinner("Tahlil qilinmoqda..."):
                detector = get_detector()
                result = detector.predict_image(img_bgr)
            handle_event(result, source=f"upload:{uploaded.name}", frame_bgr=result.annotated)

            st.markdown(threat_banner(result.threat_level), unsafe_allow_html=True)
            if result.has_fire and st.session_state.alert_sound:
                st.markdown(alarm_audio_html(), unsafe_allow_html=True)

            show_metrics(result)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<p class="muted">Asl rasm</p>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            with c2:
                st.markdown('<p class="muted">Natija</p>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

            cc1, cc2 = st.columns([1.2, 1])
            with cc1:
                st.markdown('<div class="section-title">Aniqlanganlar ro\'yxati</div>',
                            unsafe_allow_html=True)
                detection_list(result)
            with cc2:
                st.markdown('<div class="section-title">Yuklab olish</div>', unsafe_allow_html=True)
                ok, png = cv2.imencode(".png", result.annotated)
                if ok:
                    st.download_button(
                        "Annotatsiyalangan rasm",
                        data=png.tobytes(),
                        file_name=f"detected_{uploaded.name.rsplit('.', 1)[0]}.png",
                        mime="image/png",
                        use_container_width=True,
                        key="img_download",
                    )


# ---------------------------------------------------------------- VIDEO

with tab_video:
    st.markdown('<div class="section-title">Video tahlili</div>', unsafe_allow_html=True)
    vid = st.file_uploader("Video yuklang", type=["mp4", "avi", "mov", "mkv"],
                            label_visibility="collapsed", key="vid_upload")

    # Boshqaruv tugmalari
    cb1, cb2, cb3 = st.columns([1, 1, 2])
    with cb1:
        start_video = st.button(
            "▶ Boshlash", type="primary", use_container_width=True,
            disabled=(vid is None) or st.session_state.video_running,
            key="vid_start",
        )
    with cb2:
        stop_video = st.button(
            "■ To'xtatish", type="secondary", use_container_width=True,
            disabled=not st.session_state.video_running,
            key="vid_stop",
        )
    with cb3:
        if st.session_state.video_running:
            st.markdown('<div style="padding-top:8px;"><span class="live-indicator">Ishlamoqda</span></div>',
                        unsafe_allow_html=True)

    # Stop bosilsa — flagni tushiramiz va qayta yuklaymiz
    if stop_video:
        st.session_state.video_running = False
        st.rerun()

    # Start bosilsa — flagni ko'taramiz va qayta yuklaymiz
    if start_video and vid is not None:
        suffix = "." + vid.name.rsplit(".", 1)[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(vid.read())
            st.session_state["video_tmp_path"] = tmp.name
            st.session_state["video_name"] = vid.name
        st.session_state.video_running = True
        st.rerun()

    # Agar oqim ishlayotgan bo'lsa — kadrlarni qayta ishlaymiz
    if st.session_state.video_running and st.session_state.get("video_tmp_path"):
        tmp_path = st.session_state["video_tmp_path"]
        vid_name = st.session_state.get("video_name", "video")
        detector = get_detector()
        placeholder = st.empty()
        metrics_ph = st.empty()
        level_ph = st.empty()
        chart_ph = st.empty()
        sound_ph = st.empty()

        timeline: list[dict] = []
        fired = False
        frame_count = 0
        start_t = time.time()

        try:
            for result in detector.predict_video(
                tmp_path,
                frame_skip=st.session_state.frame_skip,
                imgsz=st.session_state.video_imgsz,
            ):
                frame_count += 1
                # Har bir kadrni emas, har 2-kadrni ekranga chiqaramiz (UI yangilanish kam)
                if frame_count % 2 == 1:
                    rgb = cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB)
                    placeholder.image(rgb, channels="RGB", use_container_width=True)
                    with metrics_ph.container():
                        show_metrics(result)
                    level_ph.markdown(threat_banner(result.threat_level), unsafe_allow_html=True)

                timeline.append({
                    "Kadr": result.frame_index,
                    "Olov": result.fire_count,
                    "Tutun": result.smoke_count,
                    "Ishonch": round(result.max_fire_confidence * 100, 1),
                })

                if result.has_fire and not fired and st.session_state.alert_sound:
                    sound_ph.markdown(alarm_audio_html(), unsafe_allow_html=True)
                    fired = True
                if result.has_fire:
                    handle_event(result, source=f"video:{vid_name}", frame_bgr=result.annotated)

                # Diagrammani har 20-kadrda yangilaymiz (kamroq overhead)
                if frame_count % 20 == 0:
                    df = pd.DataFrame(timeline)
                    fig = px.line(
                        df, x="Kadr", y="Ishonch",
                        title="Yong'in ishonchi (% vaqt bo'yicha)",
                        color_discrete_sequence=["#FF6B35"],
                    )
                    fig.update_layout(
                        height=240, margin=dict(l=10, r=10, t=40, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#E8EDF3"),
                    )
                    fig.update_xaxes(gridcolor="#1f2937")
                    fig.update_yaxes(gridcolor="#1f2937", range=[0, 100])
                    chart_ph.plotly_chart(fig, use_container_width=True,
                                          key=f"vid_chart_{frame_count}")

            elapsed = time.time() - start_t
            st.success(
                f"Tahlil tugadi · {frame_count} kadr · {elapsed:.1f} s · "
                f"{frame_count / max(elapsed, 1e-6):.1f} FPS",
            )
        except Exception as e:
            st.warning(f"Tahlil to'xtatildi: {type(e).__name__}")
        finally:
            st.session_state.video_running = False
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass


# ---------------------------------------------------------------- WEBCAM

with tab_webcam:
    st.markdown('<div class="section-title">Veb-kamera</div>', unsafe_allow_html=True)
    mode = st.radio(
        "Rejim",
        ["Bitta kadr (snapshot)", "Doimiy oqim (real vaqt)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Bitta kadr (snapshot)":
        cam_img = st.camera_input("Kameradan rasm oling")
        if cam_img is not None:
            file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            with st.spinner("Tahlil..."):
                detector = get_detector()
                result = detector.predict_image(img_bgr)
            handle_event(result, source="webcam-snapshot", frame_bgr=result.annotated)
            st.markdown(threat_banner(result.threat_level), unsafe_allow_html=True)
            if result.has_fire and st.session_state.alert_sound:
                st.markdown(alarm_audio_html(), unsafe_allow_html=True)
            show_metrics(result)
            st.image(cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            detection_list(result)
    else:
        st.markdown(
            '<div class="info-card">'
            '<b>Eslatma:</b> bu rejim <b>server tomonidagi</b> kamerani ishlatadi. '
            'Lokal kompyuterda ishga tushirsangiz — sizning kamerangiz.'
            '</div>',
            unsafe_allow_html=True,
        )

        # Sozlamalar
        sc1, sc2 = st.columns(2)
        with sc1:
            cam_index = st.number_input("Kamera indeksi", 0, 5, 0, key="cam_idx")
        with sc2:
            max_sec = st.number_input("Maks. davomiyligi (s)", 5, 600, 60, key="cam_max")

        # Boshqaruv tugmalari
        cc1, cc2, cc3 = st.columns([1, 1, 2])
        with cc1:
            start_cam = st.button(
                "▶ Boshlash", type="primary", use_container_width=True,
                disabled=st.session_state.webcam_running, key="cam_start",
            )
        with cc2:
            stop_cam = st.button(
                "■ To'xtatish", type="secondary", use_container_width=True,
                disabled=not st.session_state.webcam_running, key="cam_stop",
            )
        with cc3:
            if st.session_state.webcam_running:
                st.markdown(
                    '<div style="padding-top:8px;"><span class="live-indicator">Jonli efir</span></div>',
                    unsafe_allow_html=True,
                )

        if stop_cam:
            st.session_state.webcam_running = False
            st.rerun()

        if start_cam:
            st.session_state.webcam_running = True
            st.session_state["cam_index_used"] = int(cam_index)
            st.session_state["cam_max_used"] = int(max_sec)
            st.rerun()

        if st.session_state.webcam_running:
            cap = cv2.VideoCapture(int(st.session_state.get("cam_index_used", 0)))
            if not cap.isOpened():
                st.error("Kamerani ochib bo'lmadi. Indeksni tekshiring.")
                st.session_state.webcam_running = False
            else:
                detector = get_detector()
                frame_ph = st.empty()
                level_ph = st.empty()
                metrics_ph = st.empty()
                fired = False
                start_t = time.time()
                frames = 0
                limit = st.session_state.get("cam_max_used", 60)
                try:
                    while time.time() - start_t < limit:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        frames += 1
                        if frames % st.session_state.frame_skip != 0:
                            continue
                        result = detector.predict_image(
                            frame, frame_index=frames,
                            imgsz=st.session_state.video_imgsz,
                        )
                        frame_ph.image(
                            cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB),
                            channels="RGB", use_container_width=True,
                        )
                        level_ph.markdown(threat_banner(result.threat_level),
                                          unsafe_allow_html=True)
                        with metrics_ph.container():
                            show_metrics(result)
                        if result.has_fire:
                            handle_event(result, source="webcam-stream",
                                         frame_bgr=result.annotated)
                            if not fired and st.session_state.alert_sound:
                                st.markdown(alarm_audio_html(), unsafe_allow_html=True)
                                fired = True
                except Exception as e:
                    st.warning(f"Oqim to'xtatildi: {type(e).__name__}")
                finally:
                    cap.release()
                    st.session_state.webcam_running = False
                    st.success(f"Oqim tugadi. Jami {frames} kadr olindi.")


# ---------------------------------------------------------------- HISTORY

with tab_history:
    st.markdown('<div class="section-title">Hodisalar tarixi</div>', unsafe_allow_html=True)
    events = read_events(limit=500)
    if not events:
        st.markdown(
            '<div class="info-card"><p style="margin:0;color:#9CA3AF;">'
            'Hali hech qanday hodisa qayd etilmagan.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        df = pd.DataFrame(events)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(metric_card("Jami hodisalar", str(len(df)), "speed"),
                        unsafe_allow_html=True)
        with c2:
            crit = int((df["threat_level"] == "KRITIK").sum())
            st.markdown(metric_card("KRITIK", str(crit), "fire"), unsafe_allow_html=True)
        with c3:
            danger = int((df["threat_level"] == "XAVFLI").sum())
            st.markdown(metric_card("XAVFLI", str(danger), "conf"), unsafe_allow_html=True)
        with c4:
            attention = int((df["threat_level"] == "DIQQAT").sum())
            st.markdown(metric_card("DIQQAT", str(attention), "smoke"), unsafe_allow_html=True)

        st.markdown('<div class="section-title">Statistika</div>', unsafe_allow_html=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        counts = df.groupby([df["timestamp"].dt.date, "threat_level"]).size().reset_index(name="soni")
        counts.columns = ["Sana", "Daraja", "Soni"]
        if not counts.empty:
            fig = px.bar(
                counts, x="Sana", y="Soni", color="Daraja",
                color_discrete_map={
                    "KRITIK": "#C1121F",
                    "XAVFLI": "#FF6B35",
                    "DIQQAT": "#F7B538",
                    "XAVFSIZ": "#06A77D",
                },
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EDF3"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=300,
            )
            fig.update_xaxes(gridcolor="#1f2937")
            fig.update_yaxes(gridcolor="#1f2937")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-title">To\'liq jurnal</div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True, hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("CSV yuklab olish", data=csv_bytes,
                           file_name="fire_events.csv", mime="text/csv")


# ---------------------------------------------------------------- ABOUT

with tab_about:
    st.markdown('<div class="section-title">Loyiha haqida</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="info-card">
        <p>Mazkur dastur — <b>"Yong'inlarni erta aniqlash bo'yicha intellektual dastur ishlab chiqish"</b>
        mavzusidagi diplom ishi doirasida yaratilgan dasturiy yechim.</p>

        <h4 style="color:#FF6B35;margin-top:18px;">Ilmiy ahamiyati</h4>
        <p>An'anaviy tutun datchiklari yong'in rivojlangan bosqichda ishlaydi. Sun'iy intellekt
        asosidagi kompyuter ko'rish tizimlari esa <b>olovning dastlabki vizual belgilarini</b>
        soniyalar ichida aniqlaydi va inson hayotini saqlab qolish imkonini beradi.</p>

        <h4 style="color:#FF6B35;margin-top:18px;">Aniqlash algoritmi</h4>
        <ol style="color:#9CA3AF;">
          <li>Kadr YOLOv8 neyron tarmog'iga uzatiladi</li>
          <li>Tarmoq <code>fire</code> va <code>smoke</code> klasslarini bbox + confidence bilan qaytaradi</li>
          <li>Non-Maximum Suppression — bir-birining ustiga tushgan qutilarni birlashtiradi</li>
          <li>Tahdid darajasi hisoblanadi (XAVFSIZ → KRITIK)</li>
          <li>Ovozli signal + snapshot + hodisalar jurnali</li>
        </ol>

        <h4 style="color:#FF6B35;margin-top:18px;">Tahdid darajalari</h4>
        <table style="width:100%;color:#D1D5DB;">
          <tr><td><b>XAVFSIZ</b></td><td class="muted">Olov/tutun yo'q</td></tr>
          <tr><td><b>DIQQAT</b></td><td class="muted">Faqat tutun aniqlangan</td></tr>
          <tr><td><b>XAVFLI</b></td><td class="muted">Olov bor, ishonch &lt; 70%</td></tr>
          <tr><td><b>KRITIK</b></td><td class="muted">Olov + ishonch ≥ 70% — sirena</td></tr>
        </table>

        <h4 style="color:#FF6B35;margin-top:18px;">Kelajakda</h4>
        <ul style="color:#9CA3AF;">
          <li>D-Fire datasetida fine-tune qilingan maxsus model</li>
          <li>IoT sensorlar (harorat, gaz) bilan multimodal sintez</li>
          <li>SMS/Telegram bot orqali xabarnoma yuborish</li>
          <li>Bir nechta kameralarni parallel monitoring qilish</li>
          <li>Mobil ilova va dronlar bilan integratsiya</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_label = st.session_state.model_path_used or "yuklanmagan"
    st.markdown(
        f'<p class="muted" style="margin-top:14px;">Hozirgi model: <code>{model_label}</code></p>',
        unsafe_allow_html=True,
    )


# Footer
st.markdown(
    '<div class="app-footer">FireGuard AI · Diplom ishi 2026 · YOLOv8 + OpenCV + Streamlit</div>',
    unsafe_allow_html=True,
)
