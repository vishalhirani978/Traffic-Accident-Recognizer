
import cv2
import numpy as np


REGION_COLORS = [
    (255, 100, 0),
    (0, 200, 255),
    (255, 0, 255),
    (0, 255, 255)
]


def count_vehicles_in_regions(vehicles, regions):

    region_counts = {}

    for region_name, points in regions.items():

        polygon = np.array(points, dtype=np.int32)
        count = 0

        for vehicle in vehicles:

            center = vehicle["center"]

            inside = cv2.pointPolygonTest(
                polygon,
                (float(center[0]), float(center[1])),
                False
            )

            if inside >= 0:
                count += 1

        region_counts[region_name] = count

    return region_counts


def draw_regions(frame, regions, region_counts):

    for index, (region_name, points) in enumerate(regions.items()):

        color = REGION_COLORS[index % len(REGION_COLORS)]

        polygon = np.array(points, dtype=np.int32)

        cv2.polylines(
            frame,
            [polygon],
            True,
            color,
            2
        )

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
            2
        )

    return frame
