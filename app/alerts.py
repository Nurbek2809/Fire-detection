"""
Yong'in aniqlangan paytda ogohlantirish komponentlari:
 - audio signal (WAV ohangi sintez qilinadi)
 - hodisalar jurnali (CSV)
 - snapshot saqlash
"""
from __future__ import annotations

import base64
import csv
import io
import math
import struct
import wave
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = PROJECT_ROOT / "snapshots"
LOG_FILE = PROJECT_ROOT / "snapshots" / "events.csv"


def ensure_dirs() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------- audio

def generate_alarm_wav(duration_s: float = 1.5, sample_rate: int = 22050) -> bytes:
    """Sirena tipidagi ogohlantirish ohangini WAV bayt sifatida yaratadi.

    Tashqi audio fayl talab qilmaydi — barcha foydalanuvchilarda ishlaydi.
    """
    n_samples = int(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        for i in range(n_samples):
            t = i / sample_rate
            # Frekvensiya 600 Hz dan 1200 Hz gacha tebranadi (sirena)
            freq = 600 + 600 * (0.5 + 0.5 * math.sin(2 * math.pi * 2.5 * t))
            sample = int(0.5 * 32767 * math.sin(2 * math.pi * freq * t))
            w.writeframesraw(struct.pack("<h", sample))
    return buf.getvalue()


def alarm_audio_html(autoplay: bool = True) -> str:
    """Streamlit'ning st.markdown() ichida ko'rsatish uchun HTML <audio> teg."""
    audio_bytes = generate_alarm_wav()
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    auto = "autoplay" if autoplay else ""
    return (
        f'<audio {auto} controls style="width:100%">'
        f'<source src="data:audio/wav;base64,{b64}" type="audio/wav">'
        "</audio>"
    )


# ---------------------------------------------------------------- file logging

def save_snapshot(image_bgr: np.ndarray, prefix: str = "fire") -> Path:
    """Aniqlangan kadrni snapshots/ ga saqlaydi va yo'lini qaytaradi."""
    ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = SNAPSHOT_DIR / f"{prefix}_{ts}.jpg"
    cv2.imwrite(str(path), image_bgr)
    return path


def append_event(
    threat_level: str,
    fire_count: int,
    smoke_count: int,
    confidence: float,
    snapshot_path: str | None,
    source: str,
) -> None:
    """Hodisalar tarixini CSV jurnalga yozadi."""
    ensure_dirs()
    new_file = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(
                ["timestamp", "source", "threat_level",
                 "fire_count", "smoke_count", "max_confidence", "snapshot"]
            )
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            source,
            threat_level,
            fire_count,
            smoke_count,
            f"{confidence:.3f}",
            snapshot_path or "",
        ])


def read_events(limit: int = 100) -> list[dict]:
    """So'nggi `limit` ta hodisani o'qiydi (yangidan eskiga)."""
    if not LOG_FILE.exists():
        return []
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    rows.reverse()
    return rows[:limit]


__all__ = [
    "generate_alarm_wav",
    "alarm_audio_html",
    "save_snapshot",
    "append_event",
    "read_events",
    "ensure_dirs",
    "SNAPSHOT_DIR",
    "LOG_FILE",
]
