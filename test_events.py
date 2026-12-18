from events import EventDetector
from regions import count_vehicles_in_regions


def make_vehicle(track_id, history, bbox, center=None, speed=0.0):
    if center is None:
        center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    return {
        "track_id": track_id,
        "confirmed": True,
        "history": history,
        "bbox": bbox,
        "center": center,
        "speed": speed,
    }


def point_history(points, start_time=0.0, dt=0.1):
    return [
        {
            "timestamp": start_time + i * dt,
            "center": point,
            "bbox": [point[0] - 20, point[1] - 10, point[0] + 20, point[1] + 10],
            "class_id": 2,
        }
        for i, point in enumerate(points)
    ]


def integrate_positions(x0, speed_at, count, dt=0.1):
    xs = [x0]
    for i in range(1, count):
        xs.append(xs[-1] + speed_at(i * dt) * dt)
    return xs


def simulate_frames(sequences, half_w=55, half_h=40, dt=0.1):
    detector = EventDetector()
    events = []
    count = max(len(seq) for seq in sequences.values())
    for i in range(count):
        timestamp = i * dt
        vehicles = []
        for track_id, centers in sequences.items():
            visible = centers[: i + 1]
            if not visible:
                continue
            center = visible[-1]
            bbox = [center[0] - half_w, center[1] - half_h, center[0] + half_w, center[1] + half_h]
            history = [
                {
                    "timestamp": k * dt,
                    "center": point,
                    "bbox": [point[0] - 20, point[1] - 10, point[0] + 20, point[1] + 10],
                    "class_id": 2,
                }
                for k, point in enumerate(visible)
            ]
            vehicles.append(make_vehicle(track_id, history, bbox, center=center))
        events.extend(detector.detect_collisions(vehicles, timestamp))
    return events


def test_rear_end_collision_positive():
    count = 45
    leader_x = integrate_positions(320, lambda t: 30.0, count)

    def follower_speed(t):
        if t < 1.4:
            return 140.0
        if t < 1.8:
            return 140.0 - (t - 1.4) / 0.4 * 85.0
        return 55.0

    follower_x = integrate_positions(90, follower_speed, count)
    leader = [(x, 100.0) for x in leader_x]
    follower = [(x, 104.0) for x in follower_x]

    events = simulate_frames({10: leader, 20: follower})
    collisions = [e for e in events if e["type"] == "collision"]
    assert len(collisions) == 1, f"Expected one rear-end collision, got {events}"
    assert collisions[0]["track_ids"] == [10, 20]
    print("PASS Rear-end collision test | score:", round(collisions[0]["score"], 2))


def test_rear_end_negative_slow_jitter():
    count = 45
    leader = [(1046.0 + (2 if i % 3 == 0 else -1), 126.0 + (i % 5) - 2) for i in range(count)]
    follower = [(1053.0 + (i % 4) - 2, 188.0 - i * 1.0) for i in range(count)]

    events = simulate_frames({30: leader, 31: follower})
    collisions = [e for e in events if e["type"] == "collision"]
    assert not collisions, f"Expected no collision for slow jittering pair, got {events}"
    print("PASS Rear-end slow-jitter negative test")


def test_rear_end_negative_adjacent_lane_pass():
    count = 45
    leader = [(x, 120.0) for x in integrate_positions(1000, lambda t: 35.0, count)]
    follower = [(x, 165.0) for x in integrate_positions(880, lambda t: 110.0, count)]

    events = simulate_frames({40: leader, 41: follower})
    collisions = [e for e in events if e["type"] == "collision"]
    assert not collisions, f"Expected no collision for adjacent-lane pass, got {events}"
    print("PASS Rear-end adjacent-lane-pass negative test")


def test_rear_end_negative_same_lane_overtake():
    count = 45
    leader = [(x, 100.0) for x in integrate_positions(600, lambda t: 90.0, count)]
    follower = [(x, 102.0) for x in integrate_positions(480, lambda t: 150.0, count)]

    events = simulate_frames({50: leader, 51: follower})
    collisions = [e for e in events if e["type"] == "collision"]
    assert not collisions, f"Expected no collision for same-lane overtake, got {events}"
    print("PASS Rear-end same-lane-overtake negative test")



def test_collision_positive():
    approach_a = [(40 + i * 5, 100) if i < 14 else (110, 100) for i in range(20)]
    approach_b = [(180 - i * 5, 105) if i < 14 else (110, 105) for i in range(20)]
    vehicle_a = make_vehicle(1, point_history(approach_a), [90, 80, 130, 120])
    vehicle_b = make_vehicle(2, point_history(approach_b), [90, 85, 130, 125])

    detector = EventDetector()
    events = detector.detect_collisions([vehicle_a, vehicle_b], 2.0)
    assert len(events) == 1 and events[0]["type"] == "collision", f"Expected collision, got {events}"
    assert events[0]["track_ids"] == [1, 2]
    print("PASS Collision overlap test | score:", round(events[0]["score"], 2))


def test_collision_negative_static():
    static_a = make_vehicle(1, point_history([(110, 100)] * 20), [90, 80, 130, 120])
    static_b = make_vehicle(2, point_history([(110, 105)] * 20), [90, 85, 130, 125])

    detector = EventDetector()
    events = detector.detect_collisions([static_a, static_b], 2.0)
    assert len(events) == 0, f"Expected no collision for static boxes, got {events}"
    print("PASS Collision static-overlap negative test")


def test_sudden_stop_positive():
    stop_points = [(i * 20, 100) for i in range(15)] + [(280, 100)] * 6
    stopped_vehicle = make_vehicle(3, point_history(stop_points), [260, 80, 300, 120])

    detector = EventDetector()
    events = detector.detect_sudden_stops([stopped_vehicle], 2.0)
    assert len(events) == 1 and events[0]["type"] == "sudden_stop", f"Expected sudden_stop, got {events}"
    print("PASS Sudden stop test | score:", round(events[0]["score"], 2))


def test_sudden_stop_negative_gradual_queue():
    # Gradual deceleration (~20 px/s^2 < MAX_DECEL=120) and still rolling at 25 px/s
    pts = []
    x = 0.0
    for i in range(21):
        v = max(25.0, 50.0 - i * 1.2)
        x += v * 0.1
        pts.append((x, 100.0))
    queue_vehicle = make_vehicle(30, point_history(pts), [x - 20, 80, x + 20, 120])

    detector = EventDetector()
    events = detector.detect_sudden_stops([queue_vehicle], 2.0)
    assert len(events) == 0, f"Expected no sudden_stop for gradual queue, got {events}"
    print("PASS Sudden stop gradual-queue negative test")


def test_abnormal_movement_positive():
    direction_points = [(100 + i * 20, 100) for i in range(17)] + [
        (420, 100 - (i - 16) * 20) for i in range(17, 20)
    ]
    turning_vehicle = make_vehicle(4, point_history(direction_points), [400, 20, 440, 80])

    detector = EventDetector()
    events = detector.detect_abnormal_movement([turning_vehicle], 2.0)
    assert len(events) == 1 and events[0]["type"] == "abnormal_movement", f"Expected abnormal_movement, got {events}"
    print("PASS Abnormal movement test | score:", round(events[0]["score"], 2))


def test_stalled_vehicle_positive_and_traffic_jam_negative():
    regions = {"lane_1": [(0, 0), (500, 0), (500, 400), (0, 400)]}
    stalled = make_vehicle(5, point_history([(200, 200)] * 131), [180, 180, 220, 220], speed=0.0)
    moving_other = make_vehicle(6, point_history([(100 + i * 10, 150) for i in range(20)], start_time=11.0), [280, 130, 320, 170], speed=100.0)
    jammed_other = make_vehicle(7, point_history([(300, 200)] * 20, start_time=11.0), [280, 180, 320, 220], speed=0.0)

    detector = EventDetector(regions=regions)
    events = detector.detect_stalled_vehicles([stalled, moving_other], 13.0, regions=regions)
    assert len(events) == 1 and events[0]["type"] == "stalled_vehicle", f"Expected stalled_vehicle, got {events}"
    assert events[0]["region"] == "lane_1"
    print("PASS Stalled vehicle test (moving lane traffic) | score:", round(events[0]["score"], 2))

    # In a traffic jam (other vehicles stopped too), stalled_vehicle must NOT fire
    detector_jam = EventDetector(regions=regions)
    jam_events = detector_jam.detect_stalled_vehicles([stalled, jammed_other], 13.0, regions=regions)
    assert len(jam_events) == 0, f"Expected no stalled_vehicle in traffic jam, got {jam_events}"
    print("PASS Stalled vehicle traffic-jam negative test")


def test_region_counting():
    regions = {
        "lane_1": [(0, 0), (200, 0), (200, 200), (0, 200)],
        "lane_2": [(210, 0), (400, 0), (400, 200), (210, 200)],
    }
    v1 = make_vehicle(1, [], [80, 80, 120, 120])    # center (100, 100) -> lane_1
    v2 = make_vehicle(2, [], [280, 80, 320, 120])   # center (300, 100) -> lane_2
    v3 = make_vehicle(3, [], [450, 80, 490, 120])   # outside

    counts = count_vehicles_in_regions([v1, v2, v3], regions)
    assert counts == {"lane_1": 1, "lane_2": 1}, f"Unexpected counts: {counts}"
    print("PASS Region counting test:", counts)


def main():
    test_collision_positive()
    test_collision_negative_static()
    test_rear_end_collision_positive()
    test_rear_end_negative_slow_jitter()
    test_rear_end_negative_adjacent_lane_pass()
    test_rear_end_negative_same_lane_overtake()
    test_sudden_stop_positive()
    test_sudden_stop_negative_gradual_queue()
    test_abnormal_movement_positive()
    test_stalled_vehicle_positive_and_traffic_jam_negative()
    test_region_counting()
    print("\nAll unit tests passed.")


if __name__ == "__main__":
    main()
