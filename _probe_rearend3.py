import math
import cv2

from tracking import VehicleTracker
from events import EventDetector
from config import DEFAULT_FPS, COLLISION_IOU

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
        # focus around 60-90
        if 60 <= frame_index <= 90:
            # find tracks 12,27
            vmap = {v['track_id']: v for v in vehicles}
            if 12 in vmap and 27 in vmap:
                a, b = vmap[12], vmap[27]
                iou = detector.calculate_iou(a['bbox'], b['bbox'])
                print(f"f={frame_index} ts={ts:.2f} iou={iou:.3f} a_spd={a['speed']:.1f} b_spd={b['speed']:.1f} a_bbox={a['bbox']} b_bbox={b['bbox']}")
        events = detector.detect_events(vehicles, ts, regions={})
        if events:
            for e in events:
                if e['type'] == 'collision':
                    print(f"COLLISION at f={frame_index} ts={ts:.2f} score={e['score']:.3f} tids={e['track_ids']}")
        if frame_index >= 120:
            break
    cap.release()

if __name__ == '__main__':
    main()
