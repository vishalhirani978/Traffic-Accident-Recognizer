import math
from itertools import combinations

from config import (
    COLLISION_IOU,
    PRE_EVENT_WINDOW,
    POST_EVENT_WINDOW,
    SUDDEN_STOP_WINDOW,
    DIRECTION_CHANGE_DEG,
    DIRECTION_WINDOW,
    STALL_SECONDS,
    STOP_SPEED,
    MIN_MOVING_SPEED,
    MAX_DECEL,
    EVENT_COOLDOWN_SECONDS,
)
from regions import get_vehicle_regions


class EventDetector:
    """Evaluates rule-based accident indicators across tracked vehicles."""

    def __init__(self, regions=None):
        self.regions = regions or {}
        self.last_event_time = {}
        self.collision_candidates = {}

    def is_on_cooldown(self, event_type, track_ids, timestamp):
        key = (event_type, tuple(sorted(track_ids)))
        last_time = self.last_event_time.get(key)

        if last_time is not None and timestamp - last_time < EVENT_COOLDOWN_SECONDS:
            return True

        self.last_event_time[key] = timestamp
        return False

    def create_event(self, event_type, track_ids, score, bbox, timestamp, region=None):
        if self.is_on_cooldown(event_type, track_ids, timestamp):
            return None

        return {
            "type": event_type,
            "track_ids": list(track_ids),
            "score": min(max(float(score), 0.0), 1.0),
            "bbox": list(bbox),
            "timestamp": timestamp,
            "region": region,
        }

    def calculate_iou(self, box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        x1 = max(ax1, bx1)
        y1 = max(ay1, by1)
        x2 = min(ax2, bx2)
        y2 = min(ay2, by2)

        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0
        return intersection / union

    def _mean_point_and_time(self, history):
        n = len(history)
        cx = sum(item["center"][0] for item in history) / n
        cy = sum(item["center"][1] for item in history) / n
        t = sum(item["timestamp"] for item in history) / n
        return (cx, cy), t

    def _smoothed_endpoints(self, history):
        """Return smoothed start/end (center, timestamp) to reduce single-frame jitter."""
        if len(history) < 2:
            return None

        if len(history) >= 4:
            midpoint = len(history) // 2
            p1, t1 = self._mean_point_and_time(history[:midpoint])
            p2, t2 = self._mean_point_and_time(history[midpoint:])
            return p1, t1, p2, t2

        return (
            history[0]["center"],
            history[0]["timestamp"],
            history[-1]["center"],
            history[-1]["timestamp"],
        )

    def calculate_speed(self, history):
        endpoints = self._smoothed_endpoints(history)
        if endpoints is None:
            return 0.0

        p1, t1, p2, t2 = endpoints
        elapsed = t2 - t1
        if elapsed <= 0:
            return 0.0

        return math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / elapsed

    def calculate_heading(self, history):
        endpoints = self._smoothed_endpoints(history)
        if endpoints is None:
            return None

        p1, t1, p2, t2 = endpoints
        elapsed = t2 - t1
        if elapsed <= 0:
            return None

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        speed = math.hypot(dx, dy) / elapsed

        if speed < MIN_MOVING_SPEED:
            return None

        return math.degrees(math.atan2(dy, dx))

    def angle_difference(self, angle_a, angle_b):
        difference = abs(angle_a - angle_b)
        return min(difference, 360.0 - difference)

    def _union_bbox(self, box_a, box_b):
        return [
            min(box_a[0], box_b[0]),
            min(box_a[1], box_b[1]),
            max(box_a[2], box_b[2]),
            max(box_a[3], box_b[3]),
        ]

    def _max_speed_in_window(self, history, start_time, end_time):
        """Peak smoothed speed observed inside [start_time, end_time]."""
        window = [
            item for item in history if start_time <= item["timestamp"] <= end_time
        ]
        if len(window) < 2:
            return 0.0

        max_speed = self.calculate_speed(window)
        step = max(2, min(6, len(window) // 2))
        for i in range(0, len(window) - step + 1):
            spd = self.calculate_speed(window[i : i + step])
            if spd > max_speed:
                max_speed = spd
        return max_speed

    def _recent_stop_speed(self, vehicle, timestamp, window=0.5):
        recent = [
            item
            for item in vehicle["history"]
            if timestamp - window <= item["timestamp"] <= timestamp
        ]
        if len(recent) >= 2:
            return self.calculate_speed(recent)
        return vehicle.get("speed", 0.0)

    def detect_collisions(self, vehicles, timestamp):
        """Flag collisions: IoU >= threshold, >=1 moving pre-event, both stopped post-event."""
        events = []
        confirmed = [v for v in vehicles if v["confirmed"]]
        vehicle_by_id = {v["track_id"]: v for v in confirmed}

        for vehicle_a, vehicle_b in combinations(confirmed, 2):
            overlap = self.calculate_iou(vehicle_a["bbox"], vehicle_b["bbox"])
            if overlap < COLLISION_IOU:
                continue

            pair_key = tuple(sorted((vehicle_a["track_id"], vehicle_b["track_id"])))
            pre_start = timestamp - PRE_EVENT_WINDOW - POST_EVENT_WINDOW
            pre_speed_a = self._max_speed_in_window(
                vehicle_a["history"], pre_start, timestamp
            )
            pre_speed_b = self._max_speed_in_window(
                vehicle_b["history"], pre_start, timestamp
            )
            max_pre_speed = max(pre_speed_a, pre_speed_b)

            if max_pre_speed < MIN_MOVING_SPEED:
                continue

            union_box = self._union_bbox(vehicle_a["bbox"], vehicle_b["bbox"])
            existing = self.collision_candidates.get(pair_key)
            if existing is None:
                self.collision_candidates[pair_key] = {
                    "first_overlap_time": timestamp,
                    "max_iou": overlap,
                    "max_pre_speed": max_pre_speed,
                    "bbox": union_box,
                }
            else:
                existing["max_iou"] = max(existing["max_iou"], overlap)
                existing["max_pre_speed"] = max(
                    existing["max_pre_speed"], max_pre_speed
                )
                existing["bbox"] = union_box

        expired_keys = []
        for pair_key, candidate in self.collision_candidates.items():
            if timestamp - candidate["first_overlap_time"] > POST_EVENT_WINDOW:
                expired_keys.append(pair_key)
                continue

            veh_a = vehicle_by_id.get(pair_key[0])
            veh_b = vehicle_by_id.get(pair_key[1])
            if veh_a is None or veh_b is None:
                continue

            post_speed_a = self._recent_stop_speed(veh_a, timestamp)
            post_speed_b = self._recent_stop_speed(veh_b, timestamp)

            if post_speed_a <= STOP_SPEED and post_speed_b <= STOP_SPEED:
                iou_norm = min(candidate["max_iou"] / max(COLLISION_IOU * 2, 0.5), 1.0)
                speed_norm = min(
                    candidate["max_pre_speed"] / (MIN_MOVING_SPEED * 3), 1.0
                )
                score = 0.5 * iou_norm + 0.5 * speed_norm

                event = self.create_event(
                    "collision",
                    list(pair_key),
                    score,
                    self._union_bbox(veh_a["bbox"], veh_b["bbox"]),
                    timestamp,
                )
                if event:
                    events.append(event)
                expired_keys.append(pair_key)

        for key in expired_keys:
            self.collision_candidates.pop(key, None)

        return events

    def detect_sudden_stops(self, vehicles, timestamp):
        """Flag vehicles decelerating sharply from moving speed to stopped within window."""
        events = []

        for vehicle in vehicles:
            if not vehicle["confirmed"]:
                continue

            history = vehicle["history"]
            midpoint = timestamp - SUDDEN_STOP_WINDOW / 2
            start_time = timestamp - SUDDEN_STOP_WINDOW

            previous_history = [
                item for item in history if start_time <= item["timestamp"] < midpoint
            ]
            current_history = [
                item for item in history if midpoint <= item["timestamp"] <= timestamp
            ]

            if len(previous_history) < 2 or len(current_history) < 2:
                continue

            previous_speed = self.calculate_speed(previous_history)
            current_speed = self.calculate_speed(current_history)

            previous_time = (
                previous_history[0]["timestamp"] + previous_history[-1]["timestamp"]
            ) / 2
            current_time = (
                current_history[0]["timestamp"] + current_history[-1]["timestamp"]
            ) / 2
            elapsed = current_time - previous_time

            if elapsed <= 0:
                continue

            deceleration = (previous_speed - current_speed) / elapsed

            if (
                previous_speed >= MIN_MOVING_SPEED
                and current_speed <= STOP_SPEED
                and deceleration >= MAX_DECEL
            ):
                score = min(deceleration / (MAX_DECEL * 2), 1.0)
                event = self.create_event(
                    "sudden_stop",
                    [vehicle["track_id"]],
                    score,
                    vehicle["bbox"],
                    timestamp,
                )
                if event:
                    events.append(event)

        return events

    def detect_abnormal_movement(self, vehicles, timestamp):
        """Flag moving vehicles whose heading shifts sharply within DIRECTION_WINDOW."""
        events = []

        for vehicle in vehicles:
            if not vehicle["confirmed"]:
                continue

            history = vehicle["history"]
            midpoint = timestamp - DIRECTION_WINDOW / 2
            start_time = timestamp - DIRECTION_WINDOW

            previous_history = [
                item for item in history if start_time <= item["timestamp"] < midpoint
            ]
            current_history = [
                item for item in history if midpoint <= item["timestamp"] <= timestamp
            ]

            if len(previous_history) < 3 or len(current_history) < 3:
                continue

            previous_heading = self.calculate_heading(previous_history)
            current_heading = self.calculate_heading(current_history)

            if previous_heading is None or current_heading is None:
                continue

            difference = self.angle_difference(previous_heading, current_heading)

            if difference >= DIRECTION_CHANGE_DEG:
                score = min(difference / 180.0, 1.0)
                event = self.create_event(
                    "abnormal_movement",
                    [vehicle["track_id"]],
                    score,
                    vehicle["bbox"],
                    timestamp,
                )
                if event:
                    events.append(event)

        return events

    def _vehicle_current_speed(self, vehicle, timestamp):
        if "speed" in vehicle and vehicle["speed"] is not None:
            return float(vehicle["speed"])
        recent = [
            item
            for item in vehicle["history"]
            if timestamp - 0.5 <= item["timestamp"] <= timestamp
        ]
        return self.calculate_speed(recent)

    def detect_stalled_vehicles(self, vehicles, timestamp, regions=None):
        """Flag a stopped vehicle in a lane while other vehicles in the same lane keep moving."""
        events = []
        active_regions = regions if regions is not None else self.regions
        if not active_regions:
            return events

        # Precompute vehicles and their speeds per region
        region_vehicles = {name: [] for name in active_regions}
        for vehicle in vehicles:
            center = vehicle.get("center")
            if center is None:
                x1, y1, x2, y2 = vehicle["bbox"]
                center = ((x1 + x2) / 2, (y1 + y2) / 2)
            for region_name in get_vehicle_regions(center, active_regions):
                region_vehicles[region_name].append(vehicle)

        for vehicle in vehicles:
            if not vehicle["confirmed"]:
                continue

            history = vehicle["history"]
            if len(history) < 2:
                continue

            recent_history = [
                item for item in history if item["timestamp"] >= timestamp - STALL_SECONDS
            ]
            if len(recent_history) < 2:
                continue

            duration = recent_history[-1]["timestamp"] - recent_history[0]["timestamp"]
            if duration < STALL_SECONDS:
                continue

            if self.calculate_speed(recent_history) > STOP_SPEED:
                continue

            center = vehicle.get("center")
            if center is None:
                x1, y1, x2, y2 = vehicle["bbox"]
                center = ((x1 + x2) / 2, (y1 + y2) / 2)

            for region_name in get_vehicle_regions(center, active_regions):
                others = [
                    other
                    for other in region_vehicles[region_name]
                    if other["track_id"] != vehicle["track_id"]
                ]
                if not others:
                    continue

                avg_other_speed = sum(
                    self._vehicle_current_speed(other, timestamp) for other in others
                ) / len(others)

                if avg_other_speed >= MIN_MOVING_SPEED:
                    score = min(duration / (STALL_SECONDS * 1.5), 1.0)
                    event = self.create_event(
                        "stalled_vehicle",
                        [vehicle["track_id"]],
                        score,
                        vehicle["bbox"],
                        timestamp,
                        region=region_name,
                    )
                    if event:
                        events.append(event)
                    break

        return events

    def detect_events(self, vehicles, timestamp, regions=None):
        events = []
        events.extend(self.detect_collisions(vehicles, timestamp))
        events.extend(self.detect_sudden_stops(vehicles, timestamp))
        events.extend(self.detect_abnormal_movement(vehicles, timestamp))
        events.extend(self.detect_stalled_vehicles(vehicles, timestamp, regions=regions))
        return events
