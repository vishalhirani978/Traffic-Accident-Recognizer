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
    REAR_END_LATERAL_FACTOR,
    REAR_END_GAP_FACTOR,
    REAR_END_LEADER_MAX_SPEED,
    REAR_END_MIN_HISTORY_SECONDS,
    REAR_END_MIN_CLOSING,
    REAR_END_MIN_FOLLOWER_SPEED,
    REAR_END_MIN_DECEL,
    REAR_END_MIN_CONTACT_FRAMES,
    REAR_END_SLOW_SPEED,
)
from regions import get_vehicle_regions


class EventDetector:
    """Evaluates rule-based accident indicators across tracked vehicles."""

    def __init__(self, regions=None):
        self.regions = regions or {}
        self.last_event_time = {}
        self.collision_candidates = {}
        self.rear_end_candidates = {}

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

    def _recent_velocity(self, history, timestamp, window=0.4):
        """Smoothed velocity vector (px/s) over the last `window` seconds."""
        points = [
            item
            for item in history
            if timestamp - window <= item["timestamp"] <= timestamp
        ]
        if len(points) < 2:
            return (0.0, 0.0), 0.0

        if len(points) >= 4:
            midpoint = len(points) // 2
            p1, t1 = self._mean_point_and_time(points[:midpoint])
            p2, t2 = self._mean_point_and_time(points[midpoint:])
        else:
            p1 = points[0]["center"]
            t1 = points[0]["timestamp"]
            p2 = points[-1]["center"]
            t2 = points[-1]["timestamp"]

        elapsed = t2 - t1
        if elapsed <= 0:
            return (0.0, 0.0), 0.0

        vx = (p2[0] - p1[0]) / elapsed
        vy = (p2[1] - p1[1]) / elapsed
        return (vx, vy), math.hypot(vx, vy)

    def _deceleration(self, history, timestamp, window=0.4):
        """Positive value = vehicle lost speed over the last `window` seconds."""
        points = [
            item
            for item in history
            if timestamp - window <= item["timestamp"] <= timestamp
        ]
        if len(points) < 4:
            return 0.0

        midpoint = len(points) // 2
        early = points[:midpoint]
        late = points[midpoint:]
        if len(early) < 2 or len(late) < 2:
            return 0.0

        early_speed = self.calculate_speed(early)
        late_speed = self.calculate_speed(late)
        early_time = sum(item["timestamp"] for item in early) / len(early)
        late_time = sum(item["timestamp"] for item in late) / len(late)
        elapsed = late_time - early_time
        if elapsed <= 0:
            return 0.0
        return (early_speed - late_speed) / elapsed

    def _pair_direction(self, vehicle_a, vehicle_b, timestamp):
        """Shared travel direction of a pair, or None if neither is moving."""
        velocity_a, speed_a = self._recent_velocity(vehicle_a["history"], timestamp)
        velocity_b, speed_b = self._recent_velocity(vehicle_b["history"], timestamp)

        ux = velocity_a[0] + velocity_b[0]
        uy = velocity_a[1] + velocity_b[1]
        norm = math.hypot(ux, uy)

        if norm < MIN_MOVING_SPEED * 0.2:
            if speed_a >= speed_b and speed_a > 0:
                ux, uy = velocity_a
            elif speed_b > 0:
                ux, uy = velocity_b
            else:
                return None
            norm = math.hypot(ux, uy)
            if norm <= 0:
                return None

        return (ux / norm, uy / norm)

    def _has_reliable_history(self, vehicle, timestamp):
        history = vehicle["history"]
        if len(history) < 6:
            return False
        return (timestamp - history[0]["timestamp"]) >= REAR_END_MIN_HISTORY_SECONDS

    def _pair_metrics(self, leader, follower, direction, timestamp):
        """Longitudinal/lateral geometry and closing speed for an ordered pair."""
        velocity_leader, _ = self._recent_velocity(leader["history"], timestamp)
        velocity_follower, _ = self._recent_velocity(follower["history"], timestamp)

        ux, uy = direction
        leader_along = velocity_leader[0] * ux + velocity_leader[1] * uy
        follower_along = velocity_follower[0] * ux + velocity_follower[1] * uy

        dx = leader["center"][0] - follower["center"][0]
        dy = leader["center"][1] - follower["center"][1]

        longitudinal = dx * ux + dy * uy
        lateral = abs(dx * (-uy) + dy * ux)

        size_leader = max(
            leader["bbox"][2] - leader["bbox"][0],
            leader["bbox"][3] - leader["bbox"][1],
        )
        size_follower = max(
            follower["bbox"][2] - follower["bbox"][0],
            follower["bbox"][3] - follower["bbox"][1],
        )
        scale = max(1.0, (size_leader + size_follower) / 2.0)

        return {
            "longitudinal": longitudinal,
            "lateral": lateral,
            "closing": follower_along - leader_along,
            "leader_along": leader_along,
            "follower_along": follower_along,
            "scale": scale,
        }

    def _detect_rear_end_collisions(self, vehicles, timestamp):
        """Detect rear-end impacts using proximity, lane alignment and closing motion.

        Unlike the strong collision rule this does not require the boxes to reach
        COLLISION_IOU or both vehicles to fully stop. It requires a following
        vehicle to close on a slower lead vehicle in the same lane, contact to
        persist for several frames, and a sharp deceleration (or the lead track
        disappearing at impact) to confirm the impact.
        """
        events = []
        confirmed = [v for v in vehicles if v["confirmed"]]
        vehicle_by_id = {v["track_id"]: v for v in confirmed}

        # 1) Seed / update candidates from currently close, aligned, closing pairs.
        for vehicle_a, vehicle_b in combinations(confirmed, 2):
            direction = self._pair_direction(vehicle_a, vehicle_b, timestamp)
            if direction is None:
                continue

            projection_a = (
                vehicle_a["center"][0] * direction[0]
                + vehicle_a["center"][1] * direction[1]
            )
            projection_b = (
                vehicle_b["center"][0] * direction[0]
                + vehicle_b["center"][1] * direction[1]
            )
            if projection_a >= projection_b:
                leader, follower = vehicle_a, vehicle_b
            else:
                leader, follower = vehicle_b, vehicle_a

            if not self._has_reliable_history(leader, timestamp):
                continue
            if not self._has_reliable_history(follower, timestamp):
                continue

            metrics = self._pair_metrics(leader, follower, direction, timestamp)
            if metrics["follower_along"] < REAR_END_MIN_FOLLOWER_SPEED:
                continue
            if metrics["closing"] < REAR_END_MIN_CLOSING:
                continue
            if metrics["lateral"] > REAR_END_LATERAL_FACTOR * metrics["scale"]:
                continue
            if metrics["longitudinal"] > REAR_END_GAP_FACTOR * metrics["scale"]:
                continue

            pre_start = timestamp - PRE_EVENT_WINDOW
            follower_peak = self._max_speed_in_window(
                follower["history"], pre_start, timestamp
            )
            if follower_peak < MIN_MOVING_SPEED:
                continue

            # The struck vehicle must actually be slow/stopped; a follower merely
            # passing faster traffic is not a rear-end target.
            leader_recent_speed = self._recent_stop_speed(leader, timestamp)
            if leader_recent_speed > REAR_END_LEADER_MAX_SPEED:
                continue

            key = tuple(sorted((leader["track_id"], follower["track_id"])))
            candidate = self.rear_end_candidates.get(key)
            follower_decel = max(0.0, self._deceleration(follower["history"], timestamp))
            leader_decel = max(0.0, self._deceleration(leader["history"], timestamp))
            overlap = self.calculate_iou(leader["bbox"], follower["bbox"])

            if candidate is None:
                self.rear_end_candidates[key] = {
                    "leader_id": leader["track_id"],
                    "follower_id": follower["track_id"],
                    "first_contact_time": timestamp,
                    "last_contact_time": timestamp,
                    "contact_frames": 1,
                    "max_iou": overlap,
                    "max_closing": metrics["closing"],
                    "min_longitudinal": metrics["longitudinal"],
                    "max_follower_decel": follower_decel,
                    "max_leader_decel": leader_decel,
                    "latest_leader_bbox": list(leader["bbox"]),
                    "latest_follower_bbox": list(follower["bbox"]),
                }
            else:
                # Keep the originally observed leader/follower roles; if the
                # follower passes the leader this is an overtake, not a crash.
                candidate["last_contact_time"] = timestamp
                candidate["contact_frames"] += 1
                candidate["max_iou"] = max(candidate["max_iou"], overlap)
                candidate["max_closing"] = max(candidate["max_closing"], metrics["closing"])
                candidate["min_longitudinal"] = min(
                    candidate["min_longitudinal"], metrics["longitudinal"]
                )
                candidate["max_follower_decel"] = max(
                    candidate["max_follower_decel"], follower_decel
                )
                candidate["max_leader_decel"] = max(
                    candidate["max_leader_decel"], leader_decel
                )
                candidate["latest_leader_bbox"] = list(leader["bbox"])
                candidate["latest_follower_bbox"] = list(follower["bbox"])

        # 2) Confirm, reject overtakes, or expire candidates.
        for key in list(self.rear_end_candidates):
            candidate = self.rear_end_candidates[key]
            leader = vehicle_by_id.get(candidate["leader_id"])
            follower = vehicle_by_id.get(candidate["follower_id"])

            if leader is not None and follower is not None:
                direction = self._pair_direction(leader, follower, timestamp)
                if direction is not None:
                    metrics = self._pair_metrics(leader, follower, direction, timestamp)
                    candidate["latest_leader_bbox"] = list(leader["bbox"])
                    candidate["latest_follower_bbox"] = list(follower["bbox"])
                    # Follower clearly moved ahead of the leader -> normal pass.
                    if metrics["longitudinal"] < -0.6 * metrics["scale"]:
                        self.rear_end_candidates.pop(key, None)
                        continue

            contact_ok = candidate["contact_frames"] >= REAR_END_MIN_CONTACT_FRAMES
            leader_recent = (
                self._recent_stop_speed(leader, timestamp) if leader is not None else 0.0
            )
            follower_recent = (
                self._recent_stop_speed(follower, timestamp)
                if follower is not None
                else 0.0
            )

            impact = False
            if leader is not None and follower is not None:
                max_decel = max(
                    candidate["max_follower_decel"], candidate["max_leader_decel"]
                )
                if max_decel >= REAR_END_MIN_DECEL:
                    impact = True
                elif (
                    follower_recent <= REAR_END_SLOW_SPEED
                    and leader_recent <= REAR_END_SLOW_SPEED
                ):
                    impact = True
            else:
                # A track lost right at impact is common for rear-end crashes
                # (the struck vehicle is occluded or the tracker drops it).
                lost_recently = (
                    timestamp - candidate["last_contact_time"] <= POST_EVENT_WINDOW
                )
                max_decel = max(
                    candidate["max_follower_decel"], candidate["max_leader_decel"]
                )
                if lost_recently and max_decel >= REAR_END_MIN_DECEL:
                    impact = True

            if contact_ok and impact and candidate["max_closing"] >= REAR_END_MIN_CLOSING:
                union_box = self._union_bbox(
                    candidate["latest_leader_bbox"], candidate["latest_follower_bbox"]
                )
                iou_norm = min(candidate["max_iou"] / max(COLLISION_IOU, 0.2), 1.0)
                closing_norm = min(
                    candidate["max_closing"] / (MIN_MOVING_SPEED * 3), 1.0
                )
                max_decel = max(
                    candidate["max_follower_decel"], candidate["max_leader_decel"]
                )
                decel_norm = min(max_decel / (REAR_END_MIN_DECEL * 2), 1.0)
                score = 0.34 * iou_norm + 0.33 * closing_norm + 0.33 * decel_norm

                event = self.create_event(
                    "collision",
                    [candidate["leader_id"], candidate["follower_id"]],
                    score,
                    union_box,
                    timestamp,
                )
                if event:
                    events.append(event)
                self.rear_end_candidates.pop(key, None)
                continue

            if timestamp - candidate["last_contact_time"] > POST_EVENT_WINDOW:
                self.rear_end_candidates.pop(key, None)

        return events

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

        events.extend(self._detect_rear_end_collisions(vehicles, timestamp))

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
