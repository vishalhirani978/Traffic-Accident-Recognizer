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
    test_sudden_stop_positive()
    test_sudden_stop_negative_gradual_queue()
    test_abnormal_movement_positive()
    test_stalled_vehicle_positive_and_traffic_jam_negative()
    test_region_counting()
    print("\nAll unit tests passed.")


if __name__ == "__main__":
    main()
