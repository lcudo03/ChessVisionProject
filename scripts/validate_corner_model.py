from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "corner_detector"
    / "best.pt"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "corner_dataset"
    / "yolo_corner_dataset"
    / "dataset.yaml"
)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_PATH}"
        )

    model = YOLO(str(MODEL_PATH))

    metrics = model.val(
        data=str(DATA_PATH),
        split="val",
        imgsz=640,
        workers=0
    )

    print("\n--- CORNER MODEL VALIDATION ---")
    print(f"Precision:     {metrics.box.mp:.4f}")
    print(f"Recall:        {metrics.box.mr:.4f}")
    print(f"mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()