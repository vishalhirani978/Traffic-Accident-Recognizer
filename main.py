
import cv2
import time

from config import SOURCE, DEFAULT_FPS, SHOW_WINDOW, REGIONS
from tracking import VehicleTracker
from regions import count_vehicles_in_regions, draw_regions
from events import EventDetector
from outputs import EventOutputManager


def main():

    tracker = VehicleTracker()
    event_detector = EventDetector()

    cap = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {SOURCE}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = DEFAULT_FPS
        print(f"Warning: Invalid video FPS. Using default FPS: {fps}")

    is_live = (
        isinstance(SOURCE, int)
        or (
            isinstance(SOURCE, str)
            and SOURCE.lower().startswith(("rtsp://", "http://", "https://"))
        )
    )

    output_manager = EventOutputManager(fps, REGIONS)

    frame_index = 0
    start_time = time.time()

    print("Traffic Accident Recognizer started.")
    print("Vehicle detection and event recording enabled.")
    print("Press Q to stop.")

    while True:

        success, frame = cap.read()

        if not success:
            break

        if is_live:
            timestamp = time.time()
        else:
            timestamp = frame_index / fps

        vehicles = tracker.process_frame(frame, timestamp)

        events = event_detector.detect_events(
            vehicles,
            timestamp
        )

        region_counts = count_vehicles_in_regions(
            vehicles,
            REGIONS
        )

        for vehicle in vehicles:

            x1, y1, x2, y2 = map(int, vehicle["bbox"])

            label = (
                f"{vehicle['class_name']} "
                f"ID:{vehicle['track_id']} "
                f"{vehicle['confidence']:.2f}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        for event in events:

            x1, y1, x2, y2 = map(int, event["bbox"])

            label = (
                f"ALERT: {event['type']} "
                f"{event['score']:.2f}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                3
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 15, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

            print(
                f"POTENTIAL EVENT: {event['type']} | "
                f"Tracks: {event['track_ids']} | "
                f"Score: {event['score']:.2f}"
            )

        frame = draw_regions(
            frame,
            REGIONS,
            region_counts
        )

        frame_index += 1

        elapsed_time = time.time() - start_time
        processing_fps = (
            frame_index / elapsed_time
            if elapsed_time > 0 else 0
        )

        cv2.putText(
            frame,
            f"FPS: {processing_fps:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        output_manager.add_frame(
            frame,
            timestamp,
            frame_index
        )

        output_manager.register_events(
            events,
            vehicles,
            frame_index
        )

        if SHOW_WINDOW:

            cv2.imshow(
                "Traffic Accident Recognizer",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    output_manager.finish()

    cap.release()
    cv2.destroyAllWindows()

    print(f"Processed {frame_index} frames.")
    print("Output processing completed.")


if __name__ == "__main__":
    main()
