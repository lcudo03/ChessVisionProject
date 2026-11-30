from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    project_root = Path(__file__).resolve().parent.parent

    dataset_yaml = (
        project_root
        / "data"
        / "piece_dataset"
        / "chess_pieces.yaml"
    )

    if not dataset_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {dataset_yaml}"
        )

    device = 0 if torch.cuda.is_available() else "cpu"

    print("Project root:", project_root)
    print("Dataset:", dataset_yaml)
    print("CUDA available:", torch.cuda.is_available())
    print("Device:", device)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    model = YOLO("yolo26n.pt")

    model.train(
        data=str(dataset_yaml),
        epochs=50,
        imgsz=640,
        batch=8,
        device=device,
        workers=0,
        cache=False,
        project=str(project_root / "runs"),
        name="chess_pieces_v2_withChessRedDataset",
        seed=0,
        deterministic=True
    )


if __name__ == "__main__":
    main()