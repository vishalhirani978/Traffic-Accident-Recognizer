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
    max_frames = 900
    collision_events = []
    # track details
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
                collision_events.append((frame_index, ts, e, [(v['track_id'], v['class_name'], v['bbox'], v['speed'], v['confirmed']) for v in vehicles if v['track_id'] in e.get('track_ids', [])]))
        if frame_index >= max_frames:
            break
    cap.release()
    print('frames_scanned=', frame_index)
    print('collision_events_count=', len(collision_events))
    for fi, ts, e, involved in collision_events[:10]:
        print('---')
        print('frame', fi, 'ts', round(ts,2), 'type', e['type'], 'score', round(e['score'],3), 'track_ids', e['track_ids'])
        print('involved:', involved)
    # also summarize detector internal candidates if any left? (not exposed) but we can print last few frames vehicles
    print('done')

if __name__ == '__main__':
    main()
