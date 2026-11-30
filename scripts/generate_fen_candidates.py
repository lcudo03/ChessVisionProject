from pathlib import Path
import sys
import csv

import cv2


project_root = Path(__file__).resolve().parent.parent
src_path = project_root / "src"

sys.path.insert(0, str(src_path))

from pipeline import ChessVisionPipeline


images_dir = (
    project_root
    / "evaluation"
    / "images"
)

output_path = (
    project_root
    / "evaluation"
    / "fen_candidates.csv"
)

piece_model_path = (
    project_root
    / "models"
    / "piece_detector"
    / "best.pt"
)

corner_model_path = (
    project_root
    / "models"
    / "corner_detector"
    / "best.pt"
)


def main():
    pipeline = ChessVisionPipeline(
        piece_model_path=piece_model_path,
        corner_model_path=corner_model_path
    )

    image_paths = sorted(
        list(images_dir.glob("*.jpg"))
        + list(images_dir.glob("*.jpeg"))
        + list(images_dir.glob("*.png"))
    )

    results = []

    for image_path in image_paths:
        print()
        print("=" * 70)
        print(image_path.name)

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            print("Could not load image")
            continue

        try:
            result = pipeline.recognize(
                image
            )

            print()
            print("Detected board:")

            for row in result["board"]:
                print(
                    " ".join(
                        square
                        if square is not None
                        else "."
                        for square in row
                    )
                )

            print()
            print("FEN:")
            print(result["fen"])

            results.append(
                {
                    "image": image_path.name,
                    "fen": result["fen"]
                }
            )

        except Exception as error:
            print(
                f"FAILED: {error}"
            )

            results.append(
                {
                    "image": image_path.name,
                    "fen": ""
                }
            )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "fen"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print()
    print("=" * 70)
    print(
        f"Saved to: {output_path}"
    )


if __name__ == "__main__":
    main()