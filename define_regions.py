import argparse
import cv2
import numpy as np

from config import SOURCE


class RegionEditor:
    """Interactive OpenCV tool to click lane polygon points and print REGIONS config."""

    def __init__(self, frame):
        self.frame = frame
        self.points = []
        self.regions = {}
        self.region_number = 1

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            self.points.pop()

    def draw(self):
        display = self.frame.copy()

        for region_name, points in self.regions.items():
            if len(points) >= 3:
                cv2.polylines(
                    display,
                    [np.array(points, dtype="int32")],
                    True,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    display,
                    region_name,
                    points[0],
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

        for i, point in enumerate(self.points):
            cv2.circle(display, point, 5, (0, 0, 255), -1)
            if i > 0:
                cv2.line(display, self.points[i - 1], point, (0, 0, 255), 2)

        if len(self.points) >= 3:
            cv2.polylines(
                display,
                [np.array(self.points, dtype="int32")],
                False,
                (0, 0, 255),
                2,
            )

        instructions = [
            "Left click: Add point",
            "Right click: Undo point",
            "N: Save current lane",
            "C: Clear current points",
            "Q: Finish and print coordinates",
        ]

        for i, instruction in enumerate(instructions):
            cv2.putText(
                display,
                instruction,
                (10, 25 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        return display

    def run(self):
        window_name = "Define Traffic Lanes"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self.mouse_callback)

        while True:
            cv2.imshow(window_name, self.draw())
            key = cv2.waitKey(1) & 0xFF

            if key == ord("n"):
                if len(self.points) < 3:
                    print("A lane needs at least 3 points.")
                    continue
                name = f"lane_{self.region_number}"
                self.regions[name] = self.points.copy()
                print(f"Saved {name}")
                self.points.clear()
                self.region_number += 1
            elif key == ord("c"):
                self.points.clear()
                print("Cleared current unsaved points.")
            elif key == ord("q"):
                if self.points:
                    print("Unsaved points discarded.")
                break

        cv2.destroyAllWindows()

        print("\nCopy these coordinates into config.py:\n")
        print("REGIONS = {")
        for name, points in self.regions.items():
            print(f'    "{name}": {points},')
        print("}")


def main():
    parser = argparse.ArgumentParser(description="Define traffic lane polygons")
    parser.add_argument("--source", default=None, help="Override SOURCE from config.py")
    args = parser.parse_args()

    source = int(args.source) if (args.source and args.source.isdigit()) else (args.source or SOURCE)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError("Could not read the first video frame.")

    editor = RegionEditor(frame)
    editor.run()


if __name__ == "__main__":
    main()
