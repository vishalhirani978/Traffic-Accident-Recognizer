import os

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    CONFIRMATION_MODEL_PATH,
    CONFIRM_CONF,
    CONFIRM_IMGSZ,
    CONFIRM_CLASSES,
    CONFIRM_MIN_HITS,
    CONFIRM_FRAME_STRIDE,
)
from tracking import resolve_device


class AccidentConfirmer:
    """Runs a fine-tuned YOLO accident model only on frames around a rule-based event."""

    def __init__(self, model_path=CONFIRMATION_MODEL_PATH, device="auto", model=None):
        self.model_path = model_path
        self.device = resolve_device(device)
        self.confirm_classes = [c.lower() for c in CONFIRM_CLASSES]

        if model is not None:
            self.model = model
        else:
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Confirmation model not found at '{model_path}'. "
                    "Train a model with train_accident_model.py or set "
                    "ENABLE_CONFIRMATION_MODEL = False in config.py."
                )
            try:
                self.model = YOLO(model_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load confirmation model '{model_path}': {exc}"
                ) from exc

        print(f"Loaded confirmation model: {model_path} (classes: {self.model.names})")

    def _matches_accident_class(self, class_name):
        name = str(class_name).lower()
        return any(target in name for target in self.confirm_classes)

    def confirm_event(self, buffered_frames):
        """Evaluate sampled frames around a candidate event.

        Args:
            buffered_frames: list of (timestamp, frame_index, encoded_jpeg_bytes)

        Returns:
            dict with keys: confirmed (bool), score (float), hits (int), best_frame_bytes (bytes|None)
        """
        if not buffered_frames:
            return {"confirmed": False, "score": 0.0, "hits": 0, "best_frame_bytes": None}

        stride = max(1, int(CONFIRM_FRAME_STRIDE))
        sampled = buffered_frames[::stride]

        hits = 0
        best_score = 0.0
        best_frame_bytes = None

        for _, _, encoded_frame in sampled:
            frame = cv2.imdecode(
                np.frombuffer(encoded_frame, dtype="uint8"),
                cv2.IMREAD_COLOR,
            )
            if frame is None:
                continue

            results = self.model.predict(
                frame,
                conf=CONFIRM_CONF,
                imgsz=CONFIRM_IMGSZ,
                device=self.device,
                verbose=False,
            )
            result = results[0]
            if result.boxes is None or len(result.boxes) == 0:
                continue

            cls_list = result.boxes.cls.cpu().tolist()
            conf_list = result.boxes.conf.cpu().tolist()
            names = getattr(self.model, "names", {})

            frame_best = 0.0
            for cls_id, conf in zip(cls_list, conf_list):
                cls_name = names.get(int(cls_id), str(cls_id))
                if self._matches_accident_class(cls_name):
                    frame_best = max(frame_best, float(conf))

            if frame_best >= CONFIRM_CONF:
                hits += 1
                if frame_best > best_score:
                    best_score = frame_best
                    best_frame_bytes = encoded_frame

        confirmed = hits >= CONFIRM_MIN_HITS
        return {
            "confirmed": confirmed,
            "score": best_score,
            "hits": hits,
            "best_frame_bytes": best_frame_bytes,
        }
