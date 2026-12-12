import cv2
import numpy as np


REGION_COLORS = [
    (255, 100, 0),
    (0, 200, 255),
    (255, 0, 255),
    (0, 255, 255),
]


def get_vehicle_regions(center, regions):
    """Return the list of region names whose polygon contains the given center point."""
    if not regions:
        return []

    matched = []
    px, py = float(center[0]), float(center[1])

    for region_name, points in regions.items():
        if len(points) < 3:
            continue
        polygon = np.array(points, dtype=np.int32)
        if cv2.pointPolygonTest(polygon, (px, py), False) >= 0:
            matched.append(region_name)

    return matched


def count_vehicles_in_regions(vehicles, regions):
    """Count current occupancy (number of vehicles) inside each region polygon."""
    region_counts = {name: 0 for name in regions}

    for vehicle in vehicles:
        for region_name in get_vehicle_regions(vehicle["center"], regions):
            region_counts[region_name] += 1

    return region_counts


def draw_regions(frame, regions, region_counts):
    """Draw lane polygons and their live occupancy counts onto the frame."""
    for index, (region_name, points) in enumerate(regions.items()):
        if len(points) < 3:
            continue

        color = REGION_COLORS[index % len(REGION_COLORS)]
        polygon = np.array(points, dtype=np.int32)

        cv2.polylines(frame, [polygon], True, color, 2)

        label_x = int(np.mean(polygon[:, 0]))
        label_y = int(np.min(polygon[:, 1])) - 10
        label = f"{region_name}: {region_counts.get(region_name, 0)}"

        cv2.putText(
            frame,
            label,
            (label_x, max(label_y, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    return frame
