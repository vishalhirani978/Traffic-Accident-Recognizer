import argparse
import math
import time
from datetime import datetime

import cv2

from config import (
    SOURCE,
    DEVICE,
    DEFAULT_FPS,
    SHOW_WINDOW,
    SAVE_FULL_VIDEO,
    REGIONS,
    RECONNECT_ATTEMPTS,
    RECONNECT_DELAY,
    ALERT_DISPLAY_SECONDS,
    ENABLE_CONFIRMATION_MODEL,
    ENABLE_TELEGRAM_ALERTS,
)
from tracking import VehicleTracker
from regions import count_vehicles_in_regions, draw_regions
from events import EventDetector
from outputs import EventOutputManager
from confirm import AccidentConfirmer
from alerts import TelegramAlertSender


def is_live_source(source):
    return isinstance(source, int) or (
        isinstance(source, str)
        and source.lower().startswith(("rtsp://", "http://", "https://"))
    )


def open_capture(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def parse_source(raw_source):
    if isinstance(raw_source, str) and raw_source.isdigit():
        return int(raw_source)
    return raw_source


def draw_vehicles(frame, vehicles):
    for vehicle in vehicles:
        x1, y1, x2, y2 = map(int, vehicle["bbox"])
        label = (
            f"{vehicle['class_name']} "
            f"ID:{vehicle['track_id']} "
            f"{vehicle['confidence']:.2f}"
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )


def draw_active_alerts(frame, active_alerts, vehicles):
    vehicle_map = {v["track_id"]: v for v in vehicles}

    for alert in active_alerts:
        involved = [vehicle_map[tid] for tid in alert["track_ids"] if tid in vehicle_map]
        if involved:
            x1 = min(int(v["bbox"][0]) for v in involved)
            y1 = min(int(v["bbox"][1]) for v in involved)
            x2 = max(int(v["bbox"][2]) for v in involved)
            y2 = max(int(v["bbox"][3]) for v in involved)
            alert["bbox"] = [x1, y1, x2, y2]
        else:
            x1, y1, x2, y2 = map(int, alert["bbox"])

        label = f"ALERT: {alert['type']} {alert['score']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 15, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )


def main():
    parser = argparse.ArgumentParser(description="Traffic Accident Recognizer")
    parser.add_argument("--source", default=None, help="Override SOURCE from config.py")
    parser.add_argument("--no-display", action="store_true", help="Disable live display window")
    parser.add_argument("--save-full", action="store_true", help="Save full annotated output video")
    parser.add_argument("--confirm", action="store_true", help="Enable Phase 2 confirmation model")
    parser.add_argument("--telegram", action="store_true", help="Enable Phase 2 Telegram alerts")
    args = parser.parse_args()

    source = parse_source(args.source) if args.source is not None else SOURCE
    show_window = False if args.no_display else SHOW_WINDOW
    save_full = True if args.save_full else SAVE_FULL_VIDEO
    use_confirm = True if args.confirm else ENABLE_CONFIRMATION_MODEL
    use_telegram = True if args.telegram else ENABLE_TELEGRAM_ALERTS

    tracker = VehicleTracker()
    event_detector = EventDetector(regions=REGIONS)
    confirmer = AccidentConfirmer(device=DEVICE) if use_confirm else None
    alert_sender = TelegramAlertSender() if use_telegram else None
    cap = open_capture(source)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or math.isnan(fps) or fps <= 0:
        fps = DEFAULT_FPS
        print(f"Warning: Invalid or missing video FPS. Using default FPS: {fps}")

    live = is_live_source(source)
    output_manager = EventOutputManager(
        fps,
        REGIONS,
        save_full_video=save_full,
        confirmer=confirmer,
        alert_sender=alert_sender,
    )

    if show_window:
        cv2.namedWindow("Traffic Accident Recognizer", cv2.WINDOW_NORMAL)

    frame_index = 0
    start_time = time.time()
    active_alerts = []
    reconnect_tries = 0

    print(f"Traffic Accident Recognizer started on: {source}")
    print("Vehicle detection and event recording enabled.")
    if show_window:
        print("Press Q in the video window to stop.")

    try:
        while True:
            success, frame = cap.read()

            if not success:
                if live and reconnect_tries < RECONNECT_ATTEMPTS:
                    reconnect_tries += 1
                    print(
                        f"Stream disconnected. Reconnecting ({reconnect_tries}/{RECONNECT_ATTEMPTS})..."
                    )
                    cap.release()
                    time.sleep(RECONNECT_DELAY)
                    cap = cv2.VideoCapture(source)
                    if cap.isOpened():
                        continue
                if live and reconnect_tries >= RECONNECT_ATTEMPTS:
                    print("Error: Stream reconnection failed after maximum attempts.")
                break

            reconnect_tries = 0
            timestamp = time.time() if live else frame_index / fps

            vehicles = tracker.process_frame(frame, timestamp)
            events = event_detector.detect_events(vehicles, timestamp, regions=REGIONS)
            region_counts = count_vehicles_in_regions(vehicles, REGIONS)

            for event in events:
                active_alerts.append(event)
                now_str = datetime.now().strftime("%H:%M:%S")
                tracks_str = " & ".join(map(str, event["track_ids"]))
                print(
                    f"[{now_str}] DETECTED {event['type'].upper()} "
                    f"tracks {tracks_str} (score {event['score']:.2f})"
                )

            # Keep active red alert boxes visible on screen for ALERT_DISPLAY_SECONDS
            active_alerts = [
                alert
                for alert in active_alerts
                if timestamp - alert["timestamp"] <= ALERT_DISPLAY_SECONDS
            ]

            draw_vehicles(frame, vehicles)
            draw_active_alerts(frame, active_alerts, vehicles)
            frame = draw_regions(frame, REGIONS, region_counts)

            frame_index += 1
            elapsed_time = time.time() - start_time
            processing_fps = frame_index / elapsed_time if elapsed_time > 0 else 0.0

            cv2.putText(
                frame,
                f"FPS: {processing_fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
            )

            output_manager.add_frame(frame, timestamp, frame_index)
            output_manager.register_events(events, vehicles, frame_index)

            if show_window:
                cv2.imshow("Traffic Accident Recognizer", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        output_manager.finish()
        cap.release()
        if show_window:
            cv2.destroyAllWindows()

    print(f"Processed {frame_index} frames.")
    print("Output processing completed.")


if __name__ == "__main__":
    main()
