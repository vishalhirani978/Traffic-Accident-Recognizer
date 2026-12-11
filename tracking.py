
from collections import defaultdict
from ultralytics import YOLO
import math

from config import (
    MODEL,
    DEVICE,
    CONF,
    VEHICLE_CLASSES,
    SMOOTHING_FRAMES,
    HISTORY_SECONDS,
    MIN_TRACK_FRAMES,
    TRACK_TIMEOUT_SECONDS,
    MIN_MOVING_SPEED
)


class VehicleTracker:

    def __init__(self):
        self.model = YOLO(MODEL)
        self.history = defaultdict(list)
        self.last_seen = {}
        self.track_frames = defaultdict(int)

        self.class_names = self.model.names

        self.vehicle_ids = [
            class_id
            for class_id, class_name in self.class_names.items()
            if class_name in VEHICLE_CLASSES
        ]

        if not self.vehicle_ids:
            raise RuntimeError("No configured vehicle classes found in YOLO model.")

        print("Loaded model:", MODEL)
        print("Vehicle classes:", {
            class_id: self.class_names[class_id]
            for class_id in self.vehicle_ids
        })

    def process_frame(self, frame, timestamp):

        results = self.model.track(
            frame,
            persist=True,
            classes=self.vehicle_ids,
            conf=CONF,
            device=DEVICE,
            verbose=False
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

            center = (
                (x1 + x2) / 2,
                (y1 + y2) / 2
            )

            self.history[track_id].append({
                "timestamp": timestamp,
                "bbox": box,
                "center": center,
                "class_id": class_id
            })

            self.last_seen[track_id] = timestamp
            self.track_frames[track_id] += 1

            vehicle_history = self.history[track_id]

            vehicle_history[:] = [
                item for item in vehicle_history
                if timestamp - item["timestamp"] <= HISTORY_SECONDS
            ]

            window_size = min(
                SMOOTHING_FRAMES,
                len(vehicle_history) // 2
            )

            speed = 0.0
            heading = None
            smoothed_center = center

            if window_size > 0:

                previous_window = vehicle_history[-2 * window_size:-window_size]
                current_window = vehicle_history[-window_size:]

                previous_center = (
                    sum(item["center"][0] for item in previous_window) / window_size,
                    sum(item["center"][1] for item in previous_window) / window_size
                )

                smoothed_center = (
                    sum(item["center"][0] for item in current_window) / window_size,
                    sum(item["center"][1] for item in current_window) / window_size
                )

                previous_time = sum(
                    item["timestamp"] for item in previous_window
                ) / window_size

                current_time = sum(
                    item["timestamp"] for item in current_window
                ) / window_size

                time_difference = current_time - previous_time

                if time_difference > 0:

                    dx = smoothed_center[0] - previous_center[0]
                    dy = smoothed_center[1] - previous_center[1]

                    distance = math.sqrt(dx ** 2 + dy ** 2)

                    speed = distance / time_difference

                    if speed >= MIN_MOVING_SPEED:
                        heading = math.degrees(math.atan2(dy, dx))

            vehicles.append({
                "track_id": track_id,
                "class_id": class_id,
                "class_name": self.class_names[class_id],
                "confidence": float(confidence),
                "bbox": box,
                "center": center,
                "smoothed_center": smoothed_center,
                "speed": speed,
                "heading": heading,
                "track_frames": self.track_frames[track_id],
                "confirmed": self.track_frames[track_id] >= MIN_TRACK_FRAMES,
                "history": vehicle_history
            })

        self.remove_old_tracks(timestamp)

        return vehicles

    def remove_old_tracks(self, timestamp):

        expired_tracks = [
            track_id
            for track_id, last_time in self.last_seen.items()
            if timestamp - last_time > TRACK_TIMEOUT_SECONDS
        ]

        for track_id in expired_tracks:
            self.history.pop(track_id, None)
            self.last_seen.pop(track_id, None)
            self.track_frames.pop(track_id, None)
