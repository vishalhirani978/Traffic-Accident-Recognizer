
import math
from itertools import combinations

from config import (
    COLLISION_IOU,
    SUDDEN_STOP_WINDOW,
    DIRECTION_CHANGE_DEG,
    DIRECTION_WINDOW,
    STALL_SECONDS,
    STOP_SPEED,
    MIN_MOVING_SPEED,
    MAX_DECEL,
    EVENT_COOLDOWN_SECONDS,
    MIN_TRACK_FRAMES
)


class EventDetector:

    def __init__(self):
        self.last_event_time = {}

    def is_on_cooldown(self, event_type, track_ids, timestamp):

        key = (event_type, tuple(sorted(track_ids)))

        last_time = self.last_event_time.get(key)

        if last_time is not None:
            if timestamp - last_time < EVENT_COOLDOWN_SECONDS:
                return True

        self.last_event_time[key] = timestamp
        return False

    def create_event(self, event_type, track_ids, score, bbox, timestamp):

        if self.is_on_cooldown(event_type, track_ids, timestamp):
            return None

        return {
            "type": event_type,
            "track_ids": track_ids,
            "score": min(max(float(score), 0.0), 1.0),
            "bbox": bbox,
            "timestamp": timestamp
        }

    def calculate_iou(self, box_a, box_b):

        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        x1 = max(ax1, bx1)
        y1 = max(ay1, by1)
        x2 = min(ax2, bx2)
        y2 = min(ay2, by2)

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    def calculate_center(self, history):

        if not history:
            return None

        return (
            sum(item["center"][0] for item in history) / len(history),
            sum(item["center"][1] for item in history) / len(history)
        )

    def calculate_speed(self, history):

        if len(history) < 2:
            return 0.0

        first = history[0]
        last = history[-1]

        elapsed = last["timestamp"] - first["timestamp"]

        if elapsed <= 0:
            return 0.0

        dx = last["center"][0] - first["center"][0]
        dy = last["center"][1] - first["center"][1]

        return math.sqrt(dx ** 2 + dy ** 2) / elapsed

    def calculate_heading(self, history):

        if len(history) < 2:
            return None

        first = history[0]
        last = history[-1]

        dx = last["center"][0] - first["center"][0]
        dy = last["center"][1] - first["center"][1]

        distance = math.sqrt(dx ** 2 + dy ** 2)

        if distance < MIN_MOVING_SPEED * DIRECTION_WINDOW:
            return None

        return math.degrees(math.atan2(dy, dx))

    def angle_difference(self, angle_a, angle_b):

        difference = abs(angle_a - angle_b)

        return min(difference, 360 - difference)

    def detect_collisions(self, vehicles, timestamp):

        events = []

        confirmed = [
            vehicle for vehicle in vehicles
            if vehicle["confirmed"]
        ]

        for vehicle_a, vehicle_b in combinations(confirmed, 2):

            overlap = self.calculate_iou(
                vehicle_a["bbox"],
                vehicle_b["bbox"]
            )

            if overlap < COLLISION_IOU:
                continue

            x1 = min(vehicle_a["bbox"][0], vehicle_b["bbox"][0])
            y1 = min(vehicle_a["bbox"][1], vehicle_b["bbox"][1])
            x2 = max(vehicle_a["bbox"][2], vehicle_b["bbox"][2])
            y2 = max(vehicle_a["bbox"][3], vehicle_b["bbox"][3])

            event = self.create_event(
                "collision",
                [vehicle_a["track_id"], vehicle_b["track_id"]],
                overlap,
                [x1, y1, x2, y2],
                timestamp
            )

            if event:
                events.append(event)

        return events

    def detect_sudden_stops(self, vehicles, timestamp):

        events = []

        for vehicle in vehicles:

            if not vehicle["confirmed"]:
                continue

            history = vehicle["history"]

            midpoint = timestamp - SUDDEN_STOP_WINDOW / 2
            start_time = timestamp - SUDDEN_STOP_WINDOW

            previous_history = [
                item for item in history
                if start_time <= item["timestamp"] < midpoint
            ]

            current_history = [
                item for item in history
                if midpoint <= item["timestamp"] <= timestamp
            ]

            if len(previous_history) < 2 or len(current_history) < 2:
                continue

            previous_speed = self.calculate_speed(previous_history)
            current_speed = self.calculate_speed(current_history)

            previous_time = (
                previous_history[0]["timestamp"]
                + previous_history[-1]["timestamp"]
            ) / 2

            current_time = (
                current_history[0]["timestamp"]
                + current_history[-1]["timestamp"]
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
                    timestamp
                )

                if event:
                    events.append(event)

        return events

    def detect_abnormal_movement(self, vehicles, timestamp):

        events = []

        for vehicle in vehicles:

            if not vehicle["confirmed"]:
                continue

            history = vehicle["history"]

            midpoint = timestamp - DIRECTION_WINDOW / 2
            start_time = timestamp - DIRECTION_WINDOW

            previous_history = [
                item for item in history
                if start_time <= item["timestamp"] < midpoint
            ]

            current_history = [
                item for item in history
                if midpoint <= item["timestamp"] <= timestamp
            ]

            previous_heading = self.calculate_heading(previous_history)
            current_heading = self.calculate_heading(current_history)

            if previous_heading is None or current_heading is None:
                continue

            difference = self.angle_difference(
                previous_heading,
                current_heading
            )

            if difference >= DIRECTION_CHANGE_DEG:

                score = min(
                    difference / 180,
                    1.0
                )

                event = self.create_event(
                    "abnormal_movement",
                    [vehicle["track_id"]],
                    score,
                    vehicle["bbox"],
                    timestamp
                )

                if event:
                    events.append(event)

        return events

    def detect_stalled_vehicles(self, vehicles, timestamp):

        events = []

        for vehicle in vehicles:

            if not vehicle["confirmed"]:
                continue

            history = vehicle["history"]

            if len(history) < 2:
                continue

            recent_history = [
                item for item in history
                if item["timestamp"] >= timestamp - STALL_SECONDS
            ]

            if len(recent_history) < 2:
                continue

            duration = (
                recent_history[-1]["timestamp"]
                - recent_history[0]["timestamp"]
            )

            if duration < STALL_SECONDS:
                continue

            speed = self.calculate_speed(recent_history)

            if speed <= STOP_SPEED:

                score = min(
                    duration / (STALL_SECONDS * 1.5),
                    1.0
                )

                event = self.create_event(
                    "stalled_vehicle",
                    [vehicle["track_id"]],
                    score,
                    vehicle["bbox"],
                    timestamp
                )

                if event:
                    events.append(event)

        return events

    def detect_events(self, vehicles, timestamp):

        events = []

        events.extend(
            self.detect_collisions(vehicles, timestamp)
        )

        events.extend(
            self.detect_sudden_stops(vehicles, timestamp)
        )

        events.extend(
            self.detect_abnormal_movement(vehicles, timestamp)
        )

        events.extend(
            self.detect_stalled_vehicles(vehicles, timestamp)
        )

        return events
