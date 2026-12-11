
from events import EventDetector


def make_vehicle(track_id, history, bbox, speed=0):
    return {
        "track_id": track_id,
        "confirmed": True,
        "history": history,
        "bbox": bbox,
        "speed": speed
    }


def point_history(points, start_time=0):
    return [
        {
            "timestamp": start_time + i * 0.1,
            "center": point,
            "bbox": [point[0] - 20, point[1] - 10,
                     point[0] + 20, point[1] + 10],
            "class_id": 2
        }
        for i, point in enumerate(points)
    ]


def run_test(name, detector_method, vehicles, timestamp):
    detector = EventDetector()
    events = detector_method(detector, vehicles, timestamp)

    print(f"\n{name}")
    if events:
        for event in events:
            print("PASS:", event["type"], "score:", round(event["score"], 2))
    else:
        print("NO EVENT DETECTED")


def main():

    stationary_a = make_vehicle(
        1, point_history([(100, 100)] * 20),
        [80, 80, 120, 120]
    )

    stationary_b = make_vehicle(
        2, point_history([(105, 105)] * 20),
        [85, 85, 125, 125]
    )

    run_test(
        "Collision overlap test",
        EventDetector.detect_collisions,
        [stationary_a, stationary_b],
        2
    )

    stop_points = [
        (i * 20, 100) for i in range(15)
    ] + [(280, 100)] * 6

    stopped_vehicle = make_vehicle(
        3,
        point_history(stop_points),
        [260, 80, 300, 120]
    )

    run_test(
        "Sudden stop test",
        EventDetector.detect_sudden_stops,
        [stopped_vehicle],
        2
    )

    direction_points = [
        (100 + i * 20, 100) for i in range(17)
    ] + [
        (420, 100 - (i - 16) * 20)
        for i in range(17, 20)
    ]

    turning_vehicle = make_vehicle(
        4,
        point_history(direction_points),
        [400, 20, 440, 80]
    )

    run_test(
        "Abnormal movement test",
        EventDetector.detect_abnormal_movement,
        [turning_vehicle],
        2
    )

    stalled_vehicle = make_vehicle(
        5,
        point_history([(200, 200)] * 131),
        [180, 180, 220, 220]
    )

    run_test(
        "Stalled vehicle test",
        EventDetector.detect_stalled_vehicles,
        [stalled_vehicle],
        13
    )


if __name__ == "__main__":
    main()
