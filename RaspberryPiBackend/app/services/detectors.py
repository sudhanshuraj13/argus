from __future__ import annotations

import cv2
import numpy as np
from fastapi import HTTPException
from ultralytics import YOLO

from app.core.config import settings
from app.core.models import DetectionResult

object_model: YOLO | None = None
currency_model: YOLO | None = None


def load_models() -> None:
    """Load lightweight Ultralytics YOLO models for objects (yolo11n) and currency (best.pt)."""
    global object_model, currency_model

    if not settings.load_local_models:
        return

    if object_model is None:
        model_ref = str(settings.object_model_path) if settings.object_model_path.exists() else "yolo11n.pt"
        object_model = YOLO(model_ref)

    if currency_model is None and settings.currency_model_path.exists():
        currency_model = YOLO(str(settings.currency_model_path))


def decode_image(image_bytes: bytes) -> np.ndarray:
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid JPEG image")
    return frame


def _run_yolo_detection(
    model: YOLO | None,
    missing_detail: str,
    frame: np.ndarray,
    imgsz: int,
    conf: float,
) -> DetectionResult:
    if model is None:
        raise HTTPException(status_code=500, detail=missing_detail)

    results = model(frame, imgsz=imgsz, conf=conf, verbose=False)
    classes: list[str] = []
    names = getattr(model, "names", {})

    for result in results:
        if result.boxes is None:
            continue
        for class_id in result.boxes.cls.tolist():
            idx = int(class_id)
            label = names.get(idx, str(idx)) if isinstance(names, dict) else names[idx]
            classes.append(str(label))

    annotated = results[0].plot() if (settings.save_annotations and results) else None
    return DetectionResult(classes=sorted(set(classes)), count=len(classes), annotated_frame=annotated)


def analyze_object_frame(frame: np.ndarray) -> DetectionResult:
    return _run_yolo_detection(
        object_model,
        "Object model not loaded",
        frame,
        imgsz=settings.yolo_imgsz,
        conf=settings.yolo_conf,
    )


def analyze_currency_frame(frame: np.ndarray) -> DetectionResult:
    return _run_yolo_detection(
        currency_model,
        "Currency model not loaded",
        frame,
        imgsz=settings.currency_imgsz,
        conf=0.18,
    )
