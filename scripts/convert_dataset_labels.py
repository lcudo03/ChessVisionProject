from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_ROOT = PROJECT_ROOT / "downloaded_dataset"
DEST_ROOT = PROJECT_ROOT / "data" / "piece_dataset" / "labels"

CLASS_MAPPING = {
    0: 8,
    1: 11,
    2: 7,
    3: 6,
    4: 10,
    5: 9,
    6: 2,
    7: 5,
    8: 1,
    9: 0,
    10: 4,
    11: 3
}

SPLITS = {
    "train": "train",
    "valid": "val",
    "test": "test"
}


def convert_labels(source_dir: Path, destination_dir: Path):
    if not source_dir.exists():
        print(f"Labels directory not found: {source_dir}")
        return 0

    destination_dir.mkdir(parents=True, exist_ok=True)

    converted_files = 0

    for label_file in source_dir.glob("*.txt"):
        output_lines = []

        with open(label_file, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()

                if not line:
                    continue

                parts = line.split()
                old_class_id = int(parts[0])

                if old_class_id not in CLASS_MAPPING:
                    raise ValueError(
                        f"Unknown class ID {old_class_id} in file {label_file}"
                    )

                new_class_id = CLASS_MAPPING[old_class_id]
                parts[0] = str(new_class_id)

                output_lines.append(" ".join(parts))

        output_file = destination_dir / label_file.name

        with open(output_file, "w", encoding="utf-8") as file:
            file.write("\n".join(output_lines))

        converted_files += 1

    return converted_files


def main():
    total = 0

    for source_split, destination_split in SPLITS.items():
        source_dir = SOURCE_ROOT / source_split / "labels"
        destination_dir = DEST_ROOT / destination_split

        converted = convert_labels(source_dir, destination_dir)

        print(
            f"{source_split}: {converted} label files converted "
            f"-> {destination_dir}"
        )

        total += converted

    print(f"\nLabel conversion finished. Converted files: {total}")


if __name__ == "__main__":
    main()