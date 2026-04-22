"""
Demo uchun sintetik olov/tutun namuna rasmlarini yaratadi.

Bu skript haqiqiy yong'in rasmlari yo'q paytda dasturni sinash uchun mo'ljallangan.
Haqiqiy diplom himoyasi uchun siz internetdan haqiqiy yong'in rasmlarini
data/samples/ jildiga joylashtirishingiz tavsiya etiladi.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np


SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def make_background(w: int = 800, h: int = 600, kind: str = "room") -> np.ndarray:
    """Oddiy sahna foni yaratadi (xona, o'rmon yoki tun)."""
    if kind == "forest":
        # Yashil-jigarrang gradient
        img = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(h):
            t = y / h
            img[y, :] = [int(20 + 30 * t), int(60 + 60 * (1 - t)), int(20 + 40 * t)]
        # Daraxt siluetlari
        for _ in range(40):
            x = random.randint(0, w)
            y = random.randint(int(h * 0.4), h)
            r = random.randint(20, 60)
            cv2.circle(img, (x, y), r, (10, 50, 10), -1)
    elif kind == "night":
        img = np.full((h, w, 3), (15, 15, 25), dtype=np.uint8)
        for _ in range(80):
            x, y = random.randint(0, w), random.randint(0, h // 2)
            cv2.circle(img, (x, y), 1, (200, 200, 220), -1)
    else:  # room
        img = np.full((h, w, 3), (60, 70, 80), dtype=np.uint8)
        # Devor – pol chizig'i
        cv2.rectangle(img, (0, int(h * 0.7)), (w, h), (50, 60, 70), -1)
        # Mebel siluetlari
        cv2.rectangle(img, (int(w * 0.6), int(h * 0.45)),
                      (int(w * 0.95), int(h * 0.7)), (40, 40, 60), -1)
    return img


def add_flame(img: np.ndarray, cx: int, cy: int, size: int = 100) -> None:
    """Olovga o'xshash radial gradient chizadi."""
    h, w = img.shape[:2]
    overlay = img.copy()

    # Bir nechta qatlam — qizil → sariq → oq
    layers = [
        (int(size * 1.4), (0, 30, 80)),     # tashqi qora-qizil halo (BGR)
        (int(size * 1.1), (0, 80, 200)),    # qizil
        (int(size * 0.9), (0, 160, 240)),   # to'q sariq
        (int(size * 0.7), (60, 220, 255)),  # sariq
        (int(size * 0.4), (180, 245, 255)), # oqish-sariq yadro
    ]
    for r, color in layers:
        cv2.ellipse(overlay, (cx, cy), (int(r * 0.7), r),
                    0, 0, 360, color, -1)

    # Olov uchlari — bir nechta uzunchoq ellips
    for _ in range(6):
        dx = random.randint(-size // 3, size // 3)
        dy = -random.randint(size // 2, size)
        cv2.ellipse(overlay, (cx + dx, cy + dy),
                    (size // 6, size // 2), 0, 0, 360,
                    (60, 220, 255), -1)

    # Yumshatish
    overlay = cv2.GaussianBlur(overlay, (35, 35), 0)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, dst=img)


def add_smoke(img: np.ndarray, cx: int, cy: int, size: int = 150) -> None:
    """Tutunga o'xshash kulrang bulut qo'shadi."""
    overlay = img.copy()
    for _ in range(20):
        rx = random.randint(size // 3, size)
        ry = random.randint(size // 3, size)
        ox = cx + random.randint(-size // 2, size // 2)
        oy = cy + random.randint(-size, 0)
        gray = random.randint(120, 200)
        cv2.ellipse(overlay, (ox, oy), (rx, ry), 0, 0, 360,
                    (gray, gray, gray), -1)
    overlay = cv2.GaussianBlur(overlay, (51, 51), 0)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)


def make_no_fire() -> np.ndarray:
    img = make_background(kind="room")
    return img


def make_small_fire() -> np.ndarray:
    img = make_background(kind="room")
    add_smoke(img, 350, 300, size=80)
    add_flame(img, 360, 380, size=70)
    return img


def make_large_fire() -> np.ndarray:
    img = make_background(kind="forest")
    add_smoke(img, 400, 250, size=200)
    add_flame(img, 380, 400, size=150)
    add_flame(img, 500, 420, size=110)
    return img


def make_smoke_only() -> np.ndarray:
    img = make_background(kind="forest")
    add_smoke(img, 400, 350, size=180)
    return img


def make_night_fire() -> np.ndarray:
    img = make_background(kind="night")
    add_flame(img, 400, 450, size=120)
    add_flame(img, 280, 470, size=80)
    return img


def main() -> None:
    samples = {
        "01_xavfsiz_xona.jpg": make_no_fire,
        "02_kichik_olov.jpg":  make_small_fire,
        "03_katta_yongin.jpg": make_large_fire,
        "04_faqat_tutun.jpg":  make_smoke_only,
        "05_tunda_olov.jpg":   make_night_fire,
    }
    random.seed(42)
    for name, func in samples.items():
        img = func()
        out = SAMPLES_DIR / name
        cv2.imwrite(str(out), img)
        print(f"  [OK] {out.relative_to(SAMPLES_DIR.parent.parent)}")
    print(f"\nJami {len(samples)} ta namuna yaratildi: {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
