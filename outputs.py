
import cv2
import csv
import os
from collections import deque
from datetime import datetime

from config import (
    OUTPUT_DIR,
    CLIP_PRE_SECONDS,
    CLIP_POST_SECONDS
)


class EventOutputManager:

    def __init__(self, fps, regions):

        self.fps = max(float(fps), 1.0)
        self.regions = regions

        self.clips_dir = os.path.join(OUTPUT_DIR, "clips")
        self.logs_dir = os.path.join(OUTPUT_DIR, "logs")

        os.makedirs(self.clips_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

        self.csv_path = os.path.join(
            self.logs_dir,
            "events.csv"
        )

        self.buffer = deque(
            maxlen=max(1, int(self.fps * CLIP_PRE_SECONDS) + 1)
        )

        self.pending_events = []

        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "timestamp",
                    "frame_index",
                    "event_type",
                    "track_ids",
                    "classes",
                    "region",
                    "score",
                    "clip_file"
                ])

    def encode_frame(self, frame):

        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if not success:
            return None

        return encoded.tobytes()

    def add_frame(self, frame, timestamp, frame_index):

        encoded_frame = self.encode_frame(frame)

        if encoded_frame is None:
            return

        frame_data = (
            timestamp,
            frame_index,
            encoded_frame
        )

        self.buffer.append(frame_data)

        completed = []

        for pending in self.pending_events:

            pending["frames"].append(frame_data)

            if timestamp >= pending["end_time"]:
                self.save_event(pending)
                completed.append(pending)

        for pending in completed:
            self.pending_events.remove(pending)

    def get_event_details(self, event, vehicles):

        track_ids = event["track_ids"]

        involved = [
            vehicle for vehicle in vehicles
            if vehicle["track_id"] in track_ids
        ]

        classes = sorted({
            vehicle["class_name"]
            for vehicle in involved
        })

        event_regions = set()

        for vehicle in involved:

            center = vehicle["center"]

            for region_name, points in self.regions.items():

                inside = cv2.pointPolygonTest(
                    __import__("numpy").array(points, dtype="int32"),
                    (float(center[0]), float(center[1])),
                    False
                )

                if inside >= 0:
                    event_regions.add(region_name)

        return (
            ",".join(map(str, track_ids)),
            ",".join(classes) if classes else "unknown",
            ",".join(sorted(event_regions)) if event_regions else "unknown"
        )

    def register_events(self, events, vehicles, frame_index):

        for event in events:

            track_ids, classes, region = self.get_event_details(
                event,
                vehicles
            )

            pre_event_frames = [
                frame_data
                for frame_data in self.buffer
                if frame_data[0] >= (
                    event["timestamp"] - CLIP_PRE_SECONDS
                )
            ]

            self.pending_events.append({
                "event": event,
                "frame_index": frame_index,
                "track_ids": track_ids,
                "classes": classes,
                "region": region,
                "frames": list(pre_event_frames),
                "end_time": event["timestamp"] + CLIP_POST_SECONDS
            })

    def save_event(self, pending):

        event = pending["event"]

        timestamp_name = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        safe_ids = pending["track_ids"].replace(",", "-")

        filename = (
            f"{timestamp_name}_{event['type']}_{safe_ids}.mp4"
        )

        clip_path = os.path.join(
            self.clips_dir,
            filename
        )

        if not pending["frames"]:
            print("Could not save event clip: no frames available.")
            return

        first_frame = cv2.imdecode(
            __import__("numpy").frombuffer(
                pending["frames"][0][2],
                dtype="uint8"
            ),
            cv2.IMREAD_COLOR
        )

        if first_frame is None:
            print("Could not decode event clip frames.")
            return

        height, width = first_frame.shape[:2]

        writer = cv2.VideoWriter(
            clip_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height)
        )

        if not writer.isOpened():
            print("Could not create event video:", clip_path)
            return

        for _, _, encoded_frame in pending["frames"]:

            frame = cv2.imdecode(
                __import__("numpy").frombuffer(
                    encoded_frame,
                    dtype="uint8"
                ),
                cv2.IMREAD_COLOR
            )

            if frame is not None:
                writer.write(frame)

        writer.release()

        relative_path = os.path.join(
            OUTPUT_DIR,
            "clips",
            filename
        )

        with open(self.csv_path, "a", newline="") as file:

            csv_writer = csv.writer(file)

            csv_writer.writerow([
                f"{event['timestamp']:.2f}",
                pending["frame_index"],
                event["type"],
                pending["track_ids"],
                pending["classes"],
                pending["region"],
                f"{event['score']:.2f}",
                relative_path
            ])

        print("Saved event clip:", relative_path)
        print("Event logged:", event["type"])

    def finish(self):

        for pending in self.pending_events:
            self.save_event(pending)

        self.pending_events.clear()
