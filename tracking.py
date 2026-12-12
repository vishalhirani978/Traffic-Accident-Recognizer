from collections import defaultdict
import math

import torch
from ultralytics import YOLO

from config import (
    MODEL,
    DEVICE,
    IMGSZ,
    TRACKER,
    CONF,
    VEHICLE_CLASSES,
    SMOOTHING_FRAMES,
    HISTORY_SECONDS,
    MIN_TRACK_FRAMES,
    TRACK_TIMEOUT_SECONDS,
    MIN_MOVING_SPEED,
)


def resolve_device(device_setting):
    """Resolve 'auto' device setting to '0' (CUDA) or 'cpu'."""
    if str(device_setting).lower() == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return device_setting


class VehicleTracker:
    """Runs YOLO tracking per frame and maintains smoothed per-vehicle motion history."""

    def __init__(self):
        self.device = resolve_device(DEVICE)

        try:
            self.model = YOLO(MODEL)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model '{MODEL}': {exc}"
            ) from exc

        self.history = defaultdict(list)
        self.last_seen = {}
        self.track_frames = defaultdict(int)

        # Verify vehicle class indices against the loaded model's class names
        self.class_names = self.model.names
        self.vehicle_ids = [
            class_id
            for class_id, class_name in self.class_names.items()
            if class_name in VEHICLE_CLASSES
        ]

        if not self.vehicle_ids:
            raise RuntimeError(
                f"No configured vehicle classes {VEHICLE_CLASSES} found in model '{MODEL}'."
            )

        print(f"Loaded model: {MODEL} (device={self.device}, tracker={TRACKER}, imgsz={IMGSZ})")
        print(
            "Vehicle classes:",
            {class_id: self.class_names[class_id] for class_id in self.vehicle_ids},
        )

    def _compute_smoothed_motion(self, vehicle_history, fallback_center):
        """Compute smoothed center, speed (px/s), and heading (deg) from rolling history."""
        n_points = len(vehicle_history)
        recent_n = min(SMOOTHING_FRAMES, n_points)
        recent_window = vehicle_history[-recent_n:]
        smoothed_center = (
            sum(item["center"][0] for item in recent_window) / recent_n,
            sum(item["center"][1] for item in recent_window) / recent_n,
        )

        speed = 0.0
        heading = None
        window_size = min(SMOOTHING_FRAMES, n_points // 2)

        if window_size > 0:
            previous_window = vehicle_history[-2 * window_size : -window_size]
            current_window = vehicle_history[-window_size:]

            previous_center = (
                sum(item["center"][0] for item in previous_window) / window_size,
                sum(item["center"][1] for item in previous_window) / window_size,
            )
            current_center = (
                sum(item["center"][0] for item in current_window) / window_size,
                sum(item["center"][1] for item in current_window) / window_size,
            )

            previous_time = sum(item["timestamp"] for item in previous_window) / window_size
            current_time = sum(item["timestamp"] for item in current_window) / window_size
            time_difference = current_time - previous_time

            if time_difference > 0:
                dx = current_center[0] - previous_center[0]
                dy = current_center[1] - previous_center[1]
                distance = math.hypot(dx, dy)
                speed = distance / time_difference

                if speed >= MIN_MOVING_SPEED:
                    heading = math.degrees(math.atan2(dy, dx))

        return smoothed_center if n_points > 0 else fallback_center, speed, heading

    def process_frame(self, frame, timestamp):
        """Track vehicles in a single frame and return per-vehicle motion dictionaries."""
        results = self.model.track(
            frame,
            persist=True,
            classes=self.vehicle_ids,
            conf=CONF,
            imgsz=IMGSZ,
            tracker=TRACKER,
            agnostic_nms=True,
            device=self.device,
            verbose=False,
        )

        vehicles = []
        result = results[0]

        if result.boxes is None or result.boxes.id is None:
            self.remove_old_tracks(timestamp)
            return vehicles

        boxes = result.boxes.xyxy.cpu().tolist()
        class_ids = result.boxes.cls.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        track_ids = result.boxes.id.int().cpu().tolist()

        for box, class_id, confidence, track_id in zip(
            boxes, class_ids, confidences, track_ids
        ):
            class_id = int(class_id)
            track_id = int(track_id)
            x1, y1, x2, y2 = box
            center = ((x1 + x2) / 2, (y1 + y2) / 2)

            vehicle_history = self.history[track_id]
            vehicle_history.append(
                {
                    "timestamp": timestamp,
                    "bbox": box,
                    "center": center,
                    "class_id": class_id,
                }
            )
            vehicle_history[:] = [
                item
                for item in vehicle_history
                if timestamp - item["timestamp"] <= HISTORY_SECONDS
            ]

            self.last_seen[track_id] = timestamp
            self.track_frames[track_id] += 1

            smoothed_center, speed, heading = self._compute_smoothed_motion(
                vehicle_history, center
            )

            vehicles.append(
                {
                    "track_id": track_id,
                    "class_id": class_id,
                    "class_name": self.class_names.get(class_id, str(class_id)),
                    "confidence": float(confidence),
                    "bbox": box,
                    "center": center,
                    "smoothed_center": smoothed_center,
                    "speed": speed,
                    "heading": heading,
                    "track_frames": self.track_frames[track_id],
                    "confirmed": self.track_frames[track_id] >= MIN_TRACK_FRAMES,
                    "history": vehicle_history,
                }
            )

        self.remove_old_tracks(timestamp)
        return vehicles

    def remove_old_tracks(self, timestamp):
        """Remove history for tracks that have disappeared beyond TRACK_TIMEOUT_SECONDS."""
        expired_tracks = [
            track_id
            for track_id, last_time in self.last_seen.items()
            if timestamp - last_time > TRACK_TIMEOUT_SECONDS
        ]

        for track_id in expired_tracks:
            self.history.pop(track_id, None)
            self.last_seen.pop(track_id, None)
            self.track_frames.pop(track_id, None)
