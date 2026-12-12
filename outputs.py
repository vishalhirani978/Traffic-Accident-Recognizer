import csv
import os
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from config import (
    OUTPUT_DIR,
    CLIP_PRE_SECONDS,
    CLIP_POST_SECONDS,
    SAVE_FULL_VIDEO,
    REQUIRE_MODEL_CONFIRMATION,
    ALERT_ONLY_CONFIRMED,
)
from regions import get_vehicle_regions


class EventOutputManager:
    """Manages rolling frame buffer, Phase 2 confirmation, clips, CSV logs, and alerts."""

    def __init__(
        self,
        fps,
        regions,
        save_full_video=SAVE_FULL_VIDEO,
        confirmer=None,
        alert_sender=None,
    ):
        self.fps = max(float(fps), 1.0)
        self.regions = regions
        self.save_full_video = save_full_video
        self.confirmer = confirmer
        self.alert_sender = alert_sender
        self.full_video_writer = None
        self.full_video_path = None

        self.clips_dir = os.path.join(OUTPUT_DIR, "clips")
        self.logs_dir = os.path.join(OUTPUT_DIR, "logs")

        os.makedirs(self.clips_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

        self.csv_path = os.path.join(self.logs_dir, "events.csv")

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
                    "clip_file",
                ])

    def _init_full_video_writer(self, frame):
        height, width = frame.shape[:2]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.full_video_path = os.path.join(OUTPUT_DIR, f"full_{stamp}.mp4")
        self.full_video_writer = cv2.VideoWriter(
            self.full_video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not self.full_video_writer.isOpened():
            print(f"Warning: Could not create full output video: {self.full_video_path}")
            self.full_video_writer = None

    def encode_frame(self, frame):
        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
        if not success:
            return None
        return encoded.tobytes()

    def add_frame(self, frame, timestamp, frame_index):
        if self.save_full_video:
            if self.full_video_writer is None:
                self._init_full_video_writer(frame)
            if self.full_video_writer is not None:
                self.full_video_writer.write(frame)

        encoded_frame = self.encode_frame(frame)
        if encoded_frame is None:
            return

        frame_data = (timestamp, frame_index, encoded_frame)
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
        involved = [v for v in vehicles if v["track_id"] in track_ids]

        classes = sorted({v["class_name"] for v in involved})

        event_regions = set()
        if event.get("region"):
            event_regions.add(event["region"])
        for vehicle in involved:
            event_regions.update(get_vehicle_regions(vehicle["center"], self.regions))

        return (
            ",".join(map(str, track_ids)),
            ",".join(classes) if classes else "unknown",
            ",".join(sorted(event_regions)) if event_regions else "unknown",
        )

    def register_events(self, events, vehicles, frame_index):
        trigger_bytes = self.buffer[-1][2] if self.buffer else None

        for event in events:
            track_ids, classes, region = self.get_event_details(event, vehicles)
            pre_event_frames = [
                frame_data
                for frame_data in self.buffer
                if frame_data[0] >= (event["timestamp"] - CLIP_PRE_SECONDS)
            ]

            self.pending_events.append({
                "event": event,
                "frame_index": frame_index,
                "track_ids": track_ids,
                "classes": classes,
                "region": region,
                "frames": list(pre_event_frames),
                "trigger_frame_bytes": trigger_bytes,
                "end_time": event["timestamp"] + CLIP_POST_SECONDS,
            })

    def _unique_clip_path(self, event_type, track_ids_str):
        timestamp_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_ids = track_ids_str.replace(",", "-")
        base = f"{timestamp_name}_{event_type}_{safe_ids}"
        filename = f"{base}.mp4"
        clip_path = os.path.join(self.clips_dir, filename)
        counter = 2
        while os.path.exists(clip_path):
            filename = f"{base}_{counter}.mp4"
            clip_path = os.path.join(self.clips_dir, filename)
            counter += 1
        return filename, clip_path

    def save_event(self, pending):
        event = pending["event"]
        if not pending["frames"]:
            print("Could not save event clip: no frames available.")
            return

        confirmed = None
        confirm_score = 0.0
        snapshot_bytes = pending.get("trigger_frame_bytes") or pending["frames"][0][2]

        if self.confirmer is not None:
            result = self.confirmer.confirm_event(pending["frames"])
            confirmed = result["confirmed"]
            confirm_score = result["score"]
            if result["best_frame_bytes"] is not None:
                snapshot_bytes = result["best_frame_bytes"]

            if REQUIRE_MODEL_CONFIRMATION and not confirmed:
                now_str = datetime.now().strftime("%H:%M:%S")
                tracks_display = pending["track_ids"].replace(",", " & ")
                print(
                    f"[{now_str}] DISMISSED unconfirmed {event['type'].upper()} "
                    f"tracks {tracks_display} (model hits={result['hits']}, score={confirm_score:.2f})"
                )
                return

        first_frame = cv2.imdecode(
            np.frombuffer(pending["frames"][0][2], dtype="uint8"),
            cv2.IMREAD_COLOR,
        )
        if first_frame is None:
            print("Could not decode event clip frames.")
            return

        filename, clip_path = self._unique_clip_path(event["type"], pending["track_ids"])
        height, width = first_frame.shape[:2]

        writer = cv2.VideoWriter(
            clip_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not writer.isOpened():
            print("Could not create event video:", clip_path)
            return

        for _, _, encoded_frame in pending["frames"]:
            frame = cv2.imdecode(
                np.frombuffer(encoded_frame, dtype="uint8"),
                cv2.IMREAD_COLOR,
            )
            if frame is not None:
                writer.write(frame)

        writer.release()

        relative_path = os.path.join(OUTPUT_DIR, "clips", filename)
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
                relative_path,
            ])

        now_str = datetime.now().strftime("%H:%M:%S")
        tracks_display = pending["track_ids"].replace(",", " & ")
        confirm_note = ""
        if confirmed is True:
            confirm_note = f" [CONFIRMED {confirm_score:.2f}]"
        elif confirmed is False:
            confirm_note = " [UNCONFIRMED]"

        print(
            f"[{now_str}] {event['type'].upper()} tracks {tracks_display} "
            f"in {pending['region']} (score {event['score']:.2f}){confirm_note} -> clip saved ({relative_path})"
        )

        if self.alert_sender is not None and (not ALERT_ONLY_CONFIRMED or confirmed is True):
            self.alert_sender.send_alert_async(
                event,
                pending["track_ids"],
                pending["classes"],
                pending["region"],
                snapshot_bytes=snapshot_bytes,
                confirmed=confirmed,
                confirm_score=confirm_score,
            )

    def finish(self):
        for pending in self.pending_events:
            self.save_event(pending)
        self.pending_events.clear()

        if self.full_video_writer is not None:
            self.full_video_writer.release()
            self.full_video_writer = None
            print(f"Saved full annotated video: {self.full_video_path}")

        if self.alert_sender is not None:
            self.alert_sender.wait_pending()
