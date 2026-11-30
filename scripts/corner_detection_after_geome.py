from pathlib import Path
from itertools import combinations

import cv2
import numpy as np
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_DIR / "models" / "corner_detector" / "best.pt"

IMAGE_PATH = (
    PROJECT_DIR
    / "evaluation"
    / "images"
    / "chessboard_red2k_2.jpg"
)

OUTPUT_PATH = PROJECT_DIR / "corner_detection_corrected.jpg"

CONFIDENCE = 0.1


def order_points(points):
    points = np.array(points, dtype=np.float32)

    points_sorted = points[np.argsort(points[:, 1])]

    top_points = points_sorted[:2]
    bottom_points = points_sorted[2:]

    top_points = top_points[np.argsort(top_points[:, 0])]
    top_left, top_right = top_points

    bottom_points = bottom_points[np.argsort(bottom_points[:, 0])]
    bottom_left, bottom_right = bottom_points

    return {
        "top_left": tuple(top_left.astype(int)),
        "top_right": tuple(top_right.astype(int)),
        "bottom_right": tuple(bottom_right.astype(int)),
        "bottom_left": tuple(bottom_left.astype(int)),
    }

def select_board_corners(detections):

    if len(detections) < 4:
        raise RuntimeError(
            f"Wykryto tylko {len(detections)} narożniki. Potrzebne są co najmniej 4."
        )

    detections = sorted(
        detections,
        key=lambda d: d["confidence"],
        reverse=True
    )[:8]

    best_points = None
    best_area = -1

    for combination in combinations(detections, 4):
        points = np.array(
            [d["point"] for d in combination],
            dtype=np.float32
        )

        hull = cv2.convexHull(points)
        area = cv2.contourArea(hull)

        if area > best_area:
            best_area = area
            best_points = points

    return best_points


model = YOLO(str(MODEL_PATH))

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Nie można wczytać obrazu: {IMAGE_PATH}"
    )

results = model.predict(
    source=str(IMAGE_PATH),
    conf=CONFIDENCE,
    verbose=False
)

result = results[0]

detections = []

for box in result.boxes:
    confidence = float(box.conf[0])

    x1, y1, x2, y2 = map(int, box.xyxy[0])

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    detections.append({
        "point": (cx, cy),
        "confidence": confidence
    })


selected_points = select_board_corners(detections)

corners = order_points(selected_points)

polygon_order = [
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left"
]

for i in range(4):
    p1 = corners[polygon_order[i]]
    p2 = corners[polygon_order[(i + 1) % 4]]

    cv2.line(
        image,
        p1,
        p2,
        (255, 0, 0),
        4
    )

for name, point in corners.items():
    cv2.circle(image, point, 10, (0, 0, 255), -1)

    x, y = point

    if "right" in name:
        text_pos = (x - 170, y - 12)
    else:
        text_pos = (x + 10, y - 12)

    cv2.putText(
        image,
        name,
        text_pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )


cv2.imwrite(str(OUTPUT_PATH), image)

print("Zapisano:", OUTPUT_PATH)
print("Narożniki po korekcji:")

for name, point in corners.items():
    print(name, point)

cv2.imshow("Corrected corners", image)
cv2.waitKey(0)
cv2.destroyAllWindows()