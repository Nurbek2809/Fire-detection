"""
Detektor moduli uchun oddiy birlik testlari.
Ishga tushirish: python -m tests.test_detector
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.detector import FireDetector  # noqa: E402


def test_blank_image_no_fire() -> None:
    """Bo'sh kulrang rasmda olov topilmasligi kerak."""
    det = FireDetector(confidence=0.5)
    blank = np.full((480, 640, 3), 100, dtype=np.uint8)
    res = det.predict_image(blank)
    assert res.fire_count == 0, "Bo'sh rasmda olov topildi"
    assert res.threat_level == "XAVFSIZ"
    print("  [OK]Bo'sh rasmda yong'in yo'q (XAVFSIZ)")


def test_red_blob_detected_by_hsv() -> None:
    """Yorqin qizil-sariq dog' (HSV opt-in) olov sifatida belgilanishi kerak."""
    # HSV default off — bu test uchun maxsus yoqamiz
    det = FireDetector(confidence=0.9, use_hsv_fallback=True)
    img = np.full((480, 640, 3), 30, dtype=np.uint8)
    cv2.circle(img, (320, 240), 80, (40, 200, 250), -1)  # to'q sariq
    cv2.circle(img, (320, 240), 50, (60, 240, 255), -1)
    res = det.predict_image(img)
    assert res.fire_count >= 1, "Olov rangli dog' aniqlanmadi"
    print(f"  [OK]HSV (opt-in) olovni topdi (ishonch={res.max_fire_confidence:.2f})")


def test_threat_levels() -> None:
    """Threat level mantig'ini tekshiramiz."""
    from app.detector import Detection, FrameResult
    img = np.zeros((10, 10, 3), dtype=np.uint8)

    safe = FrameResult(annotated=img, detections=[], inference_ms=0)
    assert safe.threat_level == "XAVFSIZ"

    smoke_only = FrameResult(
        annotated=img,
        detections=[Detection("smoke", 0.8, (0, 0, 5, 5), False, True)],
        inference_ms=0,
    )
    assert smoke_only.threat_level == "DIQQAT"

    fire_low = FrameResult(
        annotated=img,
        detections=[Detection("fire", 0.5, (0, 0, 5, 5), True, False)],
        inference_ms=0,
    )
    assert fire_low.threat_level == "XAVFLI"

    fire_high = FrameResult(
        annotated=img,
        detections=[Detection("fire", 0.85, (0, 0, 5, 5), True, False)],
        inference_ms=0,
    )
    assert fire_high.threat_level == "KRITIK"
    print("  [OK]Tahdid darajalari to'g'ri hisoblanadi")


def main() -> None:
    print("Testlar ishga tushirilmoqda...\n")
    test_threat_levels()
    test_blank_image_no_fire()
    test_red_blob_detected_by_hsv()
    print("\n[PASS] Barcha testlar muvaffaqiyatli o'tdi!")


if __name__ == "__main__":
    main()
