"""
Yong'in va tutunni aniqlash moduli.
YOLOv8 modeliga asoslangan kompyuter ko'rish tizimi.
"""
from __future__ import annotations

import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise ImportError(
        "ultralytics paketi o'rnatilmagan. Iltimos `pip install -r requirements.txt` ni ishga tushiring."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL = MODEL_DIR / "fire_yolov8.pt"
FALLBACK_MODEL = MODEL_DIR / "yolov8n.pt"

FIRE_KEYWORDS = {"fire", "flame", "olov", "yong'in", "yongin"}
SMOKE_KEYWORDS = {"smoke", "tutun"}

# Olov-rangli COCO klasslari (false positive kamaytirish uchun e'tiborsiz qoldiriladi)
IGNORE_COCO_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
}

FIRE_COLOR = (0, 0, 255)      # BGR — qizil
FIRE_CORE_COLOR = (0, 100, 255)  # BGR — to'q sariq (yadro)
SMOKE_COLOR = (180, 180, 180) # BGR — kulrang
OTHER_COLOR = (0, 255, 0)     # BGR — yashil


@dataclass
class Detection:
    """Bitta aniqlangan obyekt haqida ma'lumot."""
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    is_fire: bool
    is_smoke: bool
    source: str = "yolo"  # "yolo" | "hsv" | "candle"

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


@dataclass
class FrameResult:
    """Bitta kadr/rasm uchun aniqlash natijasi."""
    annotated: np.ndarray
    detections: list[Detection]
    inference_ms: float
    frame_index: int = 0

    @property
    def fire_detections(self) -> list[Detection]:
        return [d for d in self.detections if d.is_fire]

    @property
    def smoke_detections(self) -> list[Detection]:
        return [d for d in self.detections if d.is_smoke]

    @property
    def fire_count(self) -> int:
        return len(self.fire_detections)

    @property
    def smoke_count(self) -> int:
        return len(self.smoke_detections)

    @property
    def has_fire(self) -> bool:
        return self.fire_count > 0

    @property
    def has_smoke(self) -> bool:
        return self.smoke_count > 0

    @property
    def max_fire_confidence(self) -> float:
        fires = [d.confidence for d in self.fire_detections]
        return max(fires) if fires else 0.0

    @property
    def threat_level(self) -> str:
        """Xavfsizlik darajasi: XAVFSIZ / DIQQAT / XAVFLI / KRITIK."""
        if self.has_fire and self.max_fire_confidence >= 0.7:
            return "KRITIK"
        if self.has_fire:
            return "XAVFLI"
        if self.has_smoke:
            return "DIQQAT"
        return "XAVFSIZ"


class FireDetector:
    """YOLOv8 asosidagi yong'in/tutun aniqlovchi.

    Avval `models/fire_yolov8.pt` (fine-tuned) izlanadi.
    Topilmasa, COCO-da o'qitilgan yengil `yolov8n.pt` ga tushadi
    va olov-rangli mintaqa tahlili (HSV multi-stage) bilan to'ldiriladi.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence: float = 0.35,
        iou: float = 0.45,
        device: str | None = None,
        show_other_objects: bool = False,
        use_hsv_fallback: bool = False,
        imgsz: int = 640,
    ) -> None:
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.device = device or "cpu"
        self.show_other_objects = show_other_objects
        # HSV qo'shimcha qatlam — default off (false positive ko'p chiqaradi).
        self.use_hsv_fallback = use_hsv_fallback
        # imgsz — kichikroq qiymat tezroq, lekin sal kam aniq.
        # 480 ≈ 2x tezroq, 320 ≈ 4x tezroq (640 ga nisbatan)
        self.imgsz = int(imgsz)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        chosen_path = self._resolve_model_path(model_path)
        self.model_path = chosen_path
        self.model = YOLO(str(chosen_path))
        self.class_names: dict[int, str] = self.model.names if hasattr(self.model, "names") else {}
        self.has_fire_class = self._detect_fire_class_in_model()

    # ------------------------------------------------------------------ utils

    def _resolve_model_path(self, requested: str | Path | None) -> Path:
        if requested:
            p = Path(requested)
            if p.exists():
                return p
        if DEFAULT_MODEL.exists():
            return DEFAULT_MODEL
        return FALLBACK_MODEL if FALLBACK_MODEL.exists() else Path("yolov8n.pt")

    def _detect_fire_class_in_model(self) -> bool:
        names = {str(n).lower() for n in self.class_names.values()}
        return bool(names & (FIRE_KEYWORDS | SMOKE_KEYWORDS))

    # ----------------------------------------------------------- main inference

    def predict_image(self, image: np.ndarray, frame_index: int = 0,
                      imgsz: int | None = None) -> FrameResult:
        """Bitta rasm/kadrga model ishlatadi va annotatsiyalangan natija qaytaradi."""
        start = time.perf_counter()
        results = self.model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            imgsz=imgsz if imgsz is not None else self.imgsz,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - start) * 1000.0

        yolo_dets = self._parse_results(results)

        # YOLO topgan tegishsiz klasslarni olib tashlaymiz (ixtiyoriy)
        if not self.show_other_objects:
            yolo_dets = [d for d in yolo_dets if d.is_fire or d.is_smoke]

        # HSV qatlami — har doim qo'shimcha himoya. Maxsus model ham
        # sintetik/past sifatli rasmlarda ba'zan o'tkazib yuboradi.
        hsv_dets: list[Detection] = []
        if self.use_hsv_fallback:
            hsv_dets = self._heuristic_fire_regions(image)

        detections = yolo_dets + hsv_dets

        # NMS — bir-birining ustiga tushgan qutilarni birlashtiramiz.
        # YOLO ishonchi yuqori bo'lsa u qoladi, HSV ishonchi past bo'lsa olib tashlanadi.
        detections = self._merge_overlapping(detections, iou_thresh=0.4)

        annotated = self._draw(image.copy(), detections)
        return FrameResult(
            annotated=annotated,
            detections=detections,
            inference_ms=inference_ms,
            frame_index=frame_index,
        )

    def _parse_results(self, results) -> list[Detection]:
        out: list[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            boxes = r.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                xyxy = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
                label = self.class_names.get(cls_id, str(cls_id))
                low = label.lower()
                # "fire-smoke" — ham olov ham tutun.
                # "factory-smoke", "fog" — faqat tutun/tuman.
                is_fire = any(k in low for k in FIRE_KEYWORDS)
                is_smoke = (any(k in low for k in SMOKE_KEYWORDS)
                            or "fog" in low or "smog" in low)
                out.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        bbox=tuple(xyxy),
                        is_fire=is_fire,
                        is_smoke=is_smoke,
                        source="yolo",
                    )
                )
        return out

    # ---------------------------------------------- HSV multi-stage fallback

    def _heuristic_fire_regions(self, image: np.ndarray) -> list[Detection]:
        """Multi-stage HSV tahlili.

        Ikki bosqich:
          1. Yorqin yadro (sham, uchqun) — V > 230 va sariq/oq ranglar
          2. Olov mintaqasi (alanga) — qizil/sariq + atrofda issiq rang

        Yadro yaqinida qizil/sariq mintaqa ham bo'lishi shart — bu false-
        positive (oq devor, lampa) ni keskin kamaytiradi.
        """
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # ----- Mask 1: yorqin sariq-oq YADRO (sham olovi, uchqun)
        # H 10..40 (sariq tomon), S 0..180 (oqdan to'q sarig'gacha), V > 220
        core_lower = np.array([10, 0, 220], dtype=np.uint8)
        core_upper = np.array([40, 200, 255], dtype=np.uint8)
        core_mask = cv2.inRange(hsv, core_lower, core_upper)

        # ----- Mask 2: olov-rangli HALQA (qizil-sariq alanga)
        flame_lower = np.array([0, 110, 160], dtype=np.uint8)
        flame_upper = np.array([35, 255, 255], dtype=np.uint8)
        flame_mask = cv2.inRange(hsv, flame_lower, flame_upper)

        # Shovqinni tozalash
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_OPEN, kernel)
        flame_mask = cv2.morphologyEx(flame_mask, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        # Birlashgan maska
        union = cv2.bitwise_or(core_mask, flame_mask)
        union = cv2.morphologyEx(union, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        # Konturlarni topish
        contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []

        # Adaptiv min_area: kichik rasmda kichik, kattada katta
        img_area = h * w
        # Kichik shamni topishi uchun min_area juda kichik
        min_area = max(60, img_area // 20000)

        detections: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)

            roi_hsv = hsv[y:y + bh, x:x + bw]
            roi_core = core_mask[y:y + bh, x:x + bw]
            roi_flame = flame_mask[y:y + bh, x:x + bw]

            core_pixels = int(np.count_nonzero(roi_core))
            flame_pixels = int(np.count_nonzero(roi_flame))
            roi_size = max(1, bw * bh)

            core_ratio = core_pixels / roi_size
            flame_ratio = flame_pixels / roi_size

            # Filter: yoki yorqin yadro + atrofida olov rangi (sham),
            #          yoki sezilarli olov mintaqasi (alanga)
            avg_v = float(np.mean(roi_hsv[:, :, 2]))
            avg_s = float(np.mean(roi_hsv[:, :, 1]))

            is_candle = (
                core_pixels > 0 and core_ratio > 0.02
                and flame_pixels > core_pixels  # yadro atrofida olov
                and avg_v > 150
            )
            is_flame = (
                flame_ratio > 0.20
                and avg_s > 80
                and area > min_area * 2
            )
            if not (is_candle or is_flame):
                continue

            # Aspect ratio: olov odatda vertikal, juda cho'zilgan gorizontal
            # yoki juda kichik yupqa shakllar — false positive bo'ladi
            aspect = bw / max(1, bh)
            if aspect > 5.0 or aspect < 0.15:
                continue

            # Ishonch: yadro va olov nisbatidan
            if is_candle and not is_flame:
                # Sham — kichik, lekin aniq
                base = 0.55
                bonus = min(0.30, core_ratio * 4 + (avg_v - 150) / 400)
                label = "olov (sham)"
                source = "candle"
            else:
                # Katta alanga
                base = 0.50
                bonus = min(0.45, flame_ratio * 0.7 + (avg_v / 255) * 0.2)
                label = "olov (HSV)"
                source = "hsv"

            confidence = float(min(0.92, base + bonus))
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    bbox=(x, y, x + bw, y + bh),
                    is_fire=True,
                    is_smoke=False,
                    source=source,
                )
            )
        return detections

    # ---------------------------------------------------- NMS / merge utility

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        a_area = (ax2 - ax1) * (ay2 - ay1)
        b_area = (bx2 - bx1) * (by2 - by1)
        return inter / float(a_area + b_area - inter)

    @classmethod
    def _merge_overlapping(cls, dets: list[Detection], iou_thresh: float = 0.4) -> list[Detection]:
        """Bir-birining ustiga tushgan qutilarni birlashtiradi.

        Ustivorlik:
          1. YOLO manbalari HSV'dan ustun (chuqur o'rganish ishonchliroq)
          2. Yuqoriroq confidence ustun
        """
        if len(dets) <= 1:
            return dets

        # YOLO oldin, keyin HSV — har bir guruh ichida confidence kamayadi
        def sort_key(d: Detection) -> tuple[int, float]:
            yolo_priority = 0 if d.source == "yolo" else 1
            return (yolo_priority, -d.confidence)

        sorted_dets = sorted(dets, key=sort_key)
        keep: list[Detection] = []
        for d in sorted_dets:
            duplicate = False
            for k in keep:
                # YOLO ↔ HSV o'rtasida ham, bir xil turlar ichida ham birlashtiriladi
                if cls._iou(d.bbox, k.bbox) >= iou_thresh:
                    # Ammo: turlar mos kelmasa (olov vs tutun) — alohida qoldiramiz
                    if d.is_fire == k.is_fire and d.is_smoke == k.is_smoke:
                        duplicate = True
                        break
            if not duplicate:
                keep.append(d)
        return keep

    # ------------------------------------------------------------ visualization

    @staticmethod
    def _draw(image: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
        for d in detections:
            if d.is_fire:
                color = FIRE_CORE_COLOR if d.source == "candle" else FIRE_COLOR
            elif d.is_smoke:
                color = SMOKE_COLOR
            else:
                color = OTHER_COLOR

            x1, y1, x2, y2 = d.bbox
            # Asosiy chiziq
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            # Burchak markerlari (zamonaviy ko'rinish)
            corner_len = max(8, min(20, (x2 - x1) // 5))
            cv2.line(image, (x1, y1), (x1 + corner_len, y1), color, 4)
            cv2.line(image, (x1, y1), (x1, y1 + corner_len), color, 4)
            cv2.line(image, (x2, y2), (x2 - corner_len, y2), color, 4)
            cv2.line(image, (x2, y2), (x2, y2 - corner_len), color, 4)

            text = f"{d.label} {d.confidence * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            label_y = max(th + 6, y1 - 6)
            # Yarim shaffof fon
            overlay = image.copy()
            cv2.rectangle(overlay, (x1, label_y - th - 6),
                          (x1 + tw + 8, label_y + 4), color, -1)
            cv2.addWeighted(overlay, 0.85, image, 0.15, 0, dst=image)
            cv2.putText(
                image, text, (x1 + 4, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
            )
        return image

    # ------------------------------------------------------------------- video

    def predict_video(
        self,
        video_path: str | Path,
        frame_skip: int = 2,
        max_frames: int | None = None,
        imgsz: int | None = 480,
    ):
        """Video bo'yicha kadr-kadr tahlil qiladi (generator).

        Default imgsz=480 — video uchun tezroq (640 ga nisbatan ~2x).
        Aniqlik biroz pasayadi, lekin video tahlil real vaqtga yaqin bo'ladi.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Videoni ochib bo'lmadi: {video_path}")

        idx = 0
        produced = 0
        try:
            while True:
                # Skip — kadrni o'qimasdan o'tkazib yuboramiz (tezroq)
                if frame_skip > 1:
                    for _ in range(frame_skip - 1):
                        cap.grab()  # decode qilmasdan kadrga o'tish
                        idx += 1
                ok, frame = cap.read()
                if not ok:
                    break
                result = self.predict_image(frame, frame_index=idx, imgsz=imgsz)
                yield result
                produced += 1
                idx += 1
                if max_frames is not None and produced >= max_frames:
                    break
        finally:
            cap.release()


# ============================================================ model download

KNOWN_FIRE_MODEL_URLS = [
    # ASOSIY: TalhaKarakoyunlu/Fire-and-Smoke-Detection — 150 epoch'da o'qitilgan,
    # toza 2 klassli model (fire, smoke), aniqligi yuqori (~50 MB)
    "https://github.com/TalhaKarakoyunlu/Fire-and-Smoke-Detection/raw/main/optimized150.pt",
    # Zaxira manbalar:
    "https://huggingface.co/touati-kamel/yolov8s-forest-fire-detection/resolve/main/model.pt",
    "https://huggingface.co/Notacodinggeek/yolov8n-fire-smoke/resolve/main/yolov8n-fire-smoke.pt",
]


def download_model_from_url(
    url: str,
    target: Path = DEFAULT_MODEL,
    progress_callback=None,
    timeout: int = 60,
) -> tuple[bool, str]:
    """URL'dan model yuklab olishga urinadi.

    Qaytaradi (success, message). progress_callback(percent: float) chaqiriladi.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            chunk = 8192
            downloaded = 0
            with open(tmp, "wb") as f:
                while True:
                    block = resp.read(chunk)
                    if not block:
                        break
                    f.write(block)
                    downloaded += len(block)
                    if progress_callback and total:
                        progress_callback(min(1.0, downloaded / total))

        if tmp.stat().st_size < 100_000:  # 100 KB dan kam — ehtimol HTML xato sahifa
            tmp.unlink(missing_ok=True)
            return False, "Yuklab olingan fayl juda kichik (URL xato bo'lishi mumkin)."

        tmp.replace(target)
        return True, f"Model muvaffaqiyatli yuklandi: {target.name} ({target.stat().st_size // 1024} KB)"
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        return False, f"HTTP xato: {e.code} {e.reason}"
    except urllib.error.URLError as e:
        tmp.unlink(missing_ok=True)
        return False, f"Tarmoq xatosi: {e.reason}"
    except Exception as e:
        tmp.unlink(missing_ok=True)
        return False, f"Xato: {type(e).__name__}: {e}"


def try_download_known_models(
    target: Path = DEFAULT_MODEL,
    progress_callback=None,
) -> tuple[bool, str]:
    """Bir nechta tanilgan URL'larni navbat bilan sinab ko'radi."""
    for url in KNOWN_FIRE_MODEL_URLS:
        ok, msg = download_model_from_url(url, target=target, progress_callback=progress_callback)
        if ok:
            return True, f"{msg}\nManba: {url}"
    return False, ("Hech qaysi tanilgan URL ishlamadi. Iltimos qo'lda yuklab olib, "
                   f"`{target}` fayli sifatida joylashtiring.")


__all__ = [
    "FireDetector",
    "FrameResult",
    "Detection",
    "download_model_from_url",
    "try_download_known_models",
    "KNOWN_FIRE_MODEL_URLS",
    "DEFAULT_MODEL",
    "FALLBACK_MODEL",
    "MODEL_DIR",
]
