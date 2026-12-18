import math
import cv2

from tracking import VehicleTracker
from events import EventDetector
from config import DEFAULT_FPS

def main():
    src = r"vidoes/rearend (3).mp4"
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 0:
        fps = DEFAULT_FPS
    tracker = VehicleTracker()
    detector = EventDetector(regions={})
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1
        ts = frame_index / fps
        vehicles = tracker.process_frame(frame, ts)
        events = detector.detect_events(vehicles, ts, regions={})
        if events:
            for e in events:
                involved = []
                for v in vehicles:
                    if v['track_id'] in e.get('track_ids', []):
                        involved.append((v['track_id'], v['class_name'], [round(x,1) for x in v['bbox']], round(v['speed'],1), v['confirmed']))
                print(f"FRAME={frame_index} ts={ts:.2f} type={e['type']} score={e['score']:.3f} tids={e['track_ids']} involved={involved}")
    cap.release()
    print('done', 'frames=', frame_index)

if __name__ == '__main__':
    main()
