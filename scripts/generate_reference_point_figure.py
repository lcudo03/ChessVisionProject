from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO



PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_PATH = PROJECT_ROOT / "tests" / "assets" / "chessboard_red2k.jpg"

CORNER_MODEL_PATH = PROJECT_ROOT / "runs" / "chess_corner_detector" / "weights" / "best.pt"
PIECE_MODEL_PATH = PROJECT_ROOT / "runs" / "chess_pieces_v2_withChessRedDataset-3" / "weights" / "best.pt"

OUTPUT_DIR = PROJECT_ROOT / "tests" / "assets"

PANEL_A_PATH = OUTPUT_DIR / "reference_point_detection.png"
PANEL_B_PATH = OUTPUT_DIR / "reference_point_homography.png"
PANEL_C_PATH = OUTPUT_DIR / "reference_point_board.png"

CORNER_CONF = 0.25
PIECE_CONF = 0.25

BOARD_SIZE = 800
REFERENCE_OFFSET = 0.12
TARGET_PIECE_CLASS = None


FILES_LEFT_TO_RIGHT = "abcdefgh"
RANKS_TOP_TO_BOTTOM = "87654321"

def check_file(path: Path, description: str):
    if path.exists():
        return

    print(f"\nNie znaleziono: {description}")
    print(path)

    if "model" in description.lower():
        print("\nDostępne pliki best.pt w projekcie:")
        found = list(PROJECT_ROOT.rglob("best.pt"))
        if not found:
            print("Brak plików best.pt.")
        else:
            for item in found:
                print(" ", item)

    raise FileNotFoundError(path)


def get_class_name(names, class_id):
    if isinstance(names, dict):
        return names[int(class_id)]
    return names[int(class_id)]


def get_detections(result):
    detections = []

    if result.boxes is None:
        return detections

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    for box, conf, class_id in zip(xyxy, confs, classes):
        x1, y1, x2, y2 = box
        detections.append({
            "class_id": int(class_id),
            "class_name": get_class_name(result.names, class_id),
            "confidence": float(conf),
            "box": (float(x1), float(y1), float(x2), float(y2))
        })

    return detections


def bbox_center(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)


def reference_point(box):
    x1, y1, x2, y2 = box
    xp = (x1 + x2) / 2
    yp = y2 - REFERENCE_OFFSET * (y2 - y1)
    return np.array([xp, yp], dtype=np.float32)


def select_corners(detections):
    required = ["top_left", "top_right", "bottom_right", "bottom_left"]
    selected = {}

    for class_name in required:
        candidates = [d for d in detections if d["class_name"] == class_name]

        if not candidates:
            available = sorted(set(d["class_name"] for d in detections))
            raise RuntimeError(
                f"Brak narożnika '{class_name}'. "
                f"Wykryte klasy: {available}"
            )

        best = max(candidates, key=lambda d: d["confidence"])
        selected[class_name] = bbox_center(best["box"])

        print(
            f"{class_name:13s} "
            f"conf={best['confidence']:.3f} "
            f"point={selected[class_name]}"
        )

    return selected


def build_homography(corners):
    source = np.array([
        corners["top_left"],
        corners["top_right"],
        corners["bottom_right"],
        corners["bottom_left"]
    ], dtype=np.float32)

    destination = np.array([
        [0, 0],
        [BOARD_SIZE - 1, 0],
        [BOARD_SIZE - 1, BOARD_SIZE - 1],
        [0, BOARD_SIZE - 1]
    ], dtype=np.float32)

    return cv2.getPerspectiveTransform(source, destination)


def transform_point(point, homography):
    points = np.array([[[point[0], point[1]]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(points, homography)
    return transformed[0, 0]


def point_inside_board(point):
    x, y = point
    return 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE


def choose_piece(detections, homography):
    candidates = detections

    if TARGET_PIECE_CLASS is not None:
        candidates = [d for d in candidates if d["class_name"] == TARGET_PIECE_CLASS]
        if not candidates:
            raise RuntimeError(f"Nie znaleziono figury klasy: {TARGET_PIECE_CLASS}")

    candidates = sorted(candidates, key=lambda d: d["confidence"], reverse=True)

    for detection in candidates:
        ref = reference_point(detection["box"])
        transformed_ref = transform_point(ref, homography)
        if point_inside_board(transformed_ref):
            return detection

    raise RuntimeError(
        "Nie znaleziono detekcji figury, której punkt odniesienia "
        "znajduje się wewnątrz planszy."
    )


def square_from_point(point):
    x, y = point
    cell_size = BOARD_SIZE / 8

    col = int(np.clip(x // cell_size, 0, 7))
    row = int(np.clip(y // cell_size, 0, 7))

    file_name = FILES_LEFT_TO_RIGHT[col]
    rank_name = RANKS_TOP_TO_BOTTOM[row]

    return f"{file_name}{rank_name}", row, col


def draw_board():
    board = np.zeros((BOARD_SIZE, BOARD_SIZE, 3), dtype=np.uint8)

    light = (181, 217, 240)
    dark = (105, 140, 180)

    cell_size = BOARD_SIZE // 8

    for row in range(8):
        for col in range(8):
            color = light if (row + col) % 2 == 0 else dark

            x1 = col * cell_size
            y1 = row * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size

            cv2.rectangle(board, (x1, y1), (x2, y2), color, -1)

    return board


def draw_grid(image):
    result = image.copy()
    cell_size = BOARD_SIZE // 8

    for i in range(9):
        p = i * cell_size
        cv2.line(result, (p, 0), (p, BOARD_SIZE), (255, 255, 255), 1)
        cv2.line(result, (0, p), (BOARD_SIZE, p), (255, 255, 255), 1)

    return result


def save_panel_rgb(image_rgb, title, output_path, board_ticks=False):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image_rgb)
    ax.set_title(title, fontsize=14, fontweight="bold")

    if board_ticks:
        cell_size = BOARD_SIZE // 8
        tick_positions = [cell_size / 2 + i * cell_size for i in range(8)]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(list(FILES_LEFT_TO_RIGHT), fontsize=11)
        ax.set_yticks(tick_positions)
        ax.set_yticklabels(list(RANKS_TOP_TO_BOTTOM), fontsize=11)
        ax.tick_params(length=0)
    else:
        ax.axis("off")

    ax.set_aspect("equal")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

check_file(IMAGE_PATH, "obraz wejściowy")
check_file(CORNER_MODEL_PATH, "model narożników")
check_file(PIECE_MODEL_PATH, "model figur")

print("\nŁadowanie modeli...")

corner_model = YOLO(str(CORNER_MODEL_PATH))
piece_model = YOLO(str(PIECE_MODEL_PATH))

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise RuntimeError(f"Nie można wczytać obrazu: {IMAGE_PATH}")

print("\n--- DETEKCJA NAROŻNIKÓW ---")

corner_result = corner_model.predict(
    source=str(IMAGE_PATH),
    conf=CORNER_CONF,
    verbose=False
)[0]

corner_detections = get_detections(corner_result)
corners = select_corners(corner_detections)
homography = build_homography(corners)


print("\n--- DETEKCJA FIGUR ---")

piece_result = piece_model.predict(
    source=str(IMAGE_PATH),
    conf=PIECE_CONF,
    verbose=False
)[0]

piece_detections = get_detections(piece_result)

if not piece_detections:
    raise RuntimeError("Model nie wykrył żadnej figury.")

selected_piece = choose_piece(piece_detections, homography)

box = selected_piece["box"]
piece_class = selected_piece["class_name"]
piece_conf = selected_piece["confidence"]

center = bbox_center(box)
ref_point = reference_point(box)

center_after_h = transform_point(center, homography)
ref_after_h = transform_point(ref_point, homography)

square, square_row, square_col = square_from_point(ref_after_h)

print("\nWybrana figura:")
print("Klasa:", piece_class)
print("Confidence:", round(piece_conf, 4))
print("Bounding box:", box)
print("Środek bbox:", center)
print("Punkt odniesienia:", ref_point)
print("Punkt po homografii:", ref_after_h)
print("Przypisane pole:", square)

panel_a = image.copy()

x1, y1, x2, y2 = map(int, box)
cv2.rectangle(panel_a, (x1, y1), (x2, y2), (0, 255, 0), 4)

cx, cy = map(int, center)
rx, ry = map(int, ref_point)

cv2.circle(panel_a, (cx, cy), 10, (0, 0, 255), -1)
cv2.circle(panel_a, (rx, ry), 10, (255, 0, 0), -1)

cv2.putText(
    panel_a,
    "srodek bbox",
    (cx + 15, cy),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.75,
    (0, 0, 255),
    2
)

cv2.putText(
    panel_a,
    "punkt odniesienia",
    (rx + 15, ry + 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.75,
    (255, 0, 0),
    2
)

corner_labels = {
    "top_left": "TL",
    "top_right": "TR",
    "bottom_right": "BR",
    "bottom_left": "BL"
}

for name, point in corners.items():
    x, y = map(int, point)
    cv2.circle(panel_a, (x, y), 9, (255, 255, 0), -1)
    cv2.putText(
        panel_a,
        corner_labels[name],
        (x + 10, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )


warped = cv2.warpPerspective(image, homography, (BOARD_SIZE, BOARD_SIZE))
panel_b = draw_grid(warped)

tcx, tcy = map(int, center_after_h)
trx, try_ = map(int, ref_after_h)

cv2.circle(panel_b, (tcx, tcy), 10, (0, 0, 255), -1)
cv2.circle(panel_b, (trx, try_), 10, (255, 0, 0), -1)

cv2.putText(
    panel_b,
    "punkt odniesienia",
    (trx + 15, try_ - 15),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 0, 0),
    2
)

cv2.putText(
    panel_b,
    "srodek bbox po H",
    (tcx + 15, tcy + 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 255),
    2
)


panel_c = draw_board()

cell_size = BOARD_SIZE // 8

sx1 = square_col * cell_size
sy1 = square_row * cell_size
sx2 = sx1 + cell_size
sy2 = sy1 + cell_size

overlay = panel_c.copy()
cv2.rectangle(overlay, (sx1, sy1), (sx2, sy2), (100, 190, 100), -1)
panel_c = cv2.addWeighted(overlay, 0.55, panel_c, 0.45, 0)

cv2.circle(panel_c, (trx, try_), 12, (255, 0, 0), -1)

panel_a_rgb = cv2.cvtColor(panel_a, cv2.COLOR_BGR2RGB)
panel_b_rgb = cv2.cvtColor(panel_b, cv2.COLOR_BGR2RGB)
panel_c_rgb = cv2.cvtColor(panel_c, cv2.COLOR_BGR2RGB)

save_panel_rgb(
    panel_a_rgb,
    "(a) Detekcja figury na obrazie wejsciowym",
    PANEL_A_PATH,
    board_ticks=False
)

save_panel_rgb(
    panel_b_rgb,
    "(b) Polozenie punktow po transformacji homograficznej",
    PANEL_B_PATH,
    board_ticks=False
)

save_panel_rgb(
    panel_c_rgb,
    f"(c) Przypisanie figury do pola {square}",
    PANEL_C_PATH,
    board_ticks=True
)

print("\nGotowe.")
print("Zapisano pliki:")
print(PANEL_A_PATH)
print(PANEL_B_PATH)
print(PANEL_C_PATH)