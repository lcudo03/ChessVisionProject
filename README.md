# Chess Vision Project

System for automatic chess position recognition from images and chess position analysis.

The project was developed as part of an engineering thesis. It combines computer vision, YOLO-based object detection, perspective transformation and chess engine algorithms.

## Pipeline

The system processes an image using the following pipeline:

Image  
→ chessboard corner detection  
→ homography calculation  
→ YOLO-based chess piece detection  
→ mapping pieces to board squares  
→ board representation  
→ FEN generation  
→ custom chess engine / Stockfish analysis

Two independently trained YOLO models are used:

- a chessboard corner detector,
- a chess piece detector.

The detected corners are used to calculate a homography. Each detected chess piece is then mapped to the corresponding board square.

The reconstructed position is converted to FEN format and can be analyzed using either the custom chess engine or Stockfish.

## Project structure

```text
ChessVisionProject/
├── data/
│   ├── corner_dataset/
│   └── piece_dataset/
│
├── engine/
│   └── stockfish.exe
│
├── evaluation/
│
├── models/
│   ├── corner_detector/
│   │   └── best.pt
│   └── piece_detector/
│       └── best.pt
│
├── scripts/
│   ├── analyze_dataset.py
│   ├── compare_engines.py
│   ├── convert_dataset_labels.py
│   ├── copy_dataset_images.py
│   ├── evaluate_pipeline.py
│   ├── generate_test_positions.py
│   ├── merge_chessred2k.py
│   ├── train_corner_detector.py
│   └── train_piece_detector.py
│
├── src/
│   ├── chess_engine/
│   ├── chess_logic/
│   ├── piece_detection/
│   ├── vision/
│   ├── main.py
│   └── pipeline.py
│
├── tests/
│   ├── assets/
│   ├── integration/
│   ├── manual/
│   └── unit/
│
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

### Main directories

- `src/vision` - chessboard corner detection and homography calculation
- `src/piece_detection` - chess piece detection and board-square assignment
- `src/chess_logic` - board representation, FEN generation and custom evaluation
- `src/chess_engine` - chess search algorithms and Stockfish integration
- `scripts` - dataset preparation, training and evaluation scripts
- `evaluation` - results generated during system evaluation
- `tests` - unit, integration and manual tests, including sample images in `tests/assets`
- `models` - trained YOLO model weights
- `data` - dataset configuration files

## Requirements

- Python 3
- Stockfish
- Python packages listed in `requirements.txt`

The project was developed and tested primarily on Windows.

## Installation

Clone the repository:

```bash
git clone https://github.com/lcudo03/ChessVisionProject.git
cd ChessVisionProject
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Trained YOLO models

The repository contains two trained YOLO models required by the vision pipeline:

```text
models/
├── corner_detector/
│   └── best.pt
└── piece_detector/
    └── best.pt
```

The corner detector identifies four chessboard corners:

- `top_left`
- `top_right`
- `bottom_left`
- `bottom_right`

The piece detector recognizes 12 classes corresponding to six chess piece types for both colors.

## Example test images

Example chessboard images are available in:

```text
tests/assets/
```

These images can be used to quickly test the complete recognition pipeline without providing your own input image.

Example:

```bash
python src/main.py --image tests/assets/chessboard_red2k.jpg
```

Other sample images available in the same directory can also be used:

```bash
python src/main.py --image tests/assets/chess_board.jpg
```

The sample images are intended for testing and demonstration of:

- chessboard corner detection,
- chess piece detection,
- perspective transformation,
- board reconstruction,
- FEN generation,
- chess position analysis.

## Stockfish

Stockfish is not included in the repository.

Download Stockfish from the official website:

https://stockfishchess.org/

On Windows, place the executable in:

```text
engine/
└── stockfish.exe
```

The default application configuration expects Stockfish at:

```text
engine/stockfish.exe
```

A different executable location can also be specified using the `--stockfish` argument.

## Running the application

Run the application using the default test image:

```bash
python src/main.py
```

Run the application using a selected image:

```bash
python src/main.py --image tests/assets/chessboard_red2k.jpg
```

An image located outside the repository can also be used:

```bash
python src/main.py --image "C:\path\to\board.jpg"
```

### Side to move

White is used by default.

To specify that Black is to move:

```bash
python src/main.py --image tests/assets/chessboard_red2k.jpg --color b
```

Possible values are:

```text
w - White
b - Black
```

## Running without Stockfish

The complete vision pipeline and custom chess engine can be used without installing Stockfish:

```bash
python src/main.py --skip-stockfish
```

This runs:

```text
image
→ corner detection
→ homography
→ piece detection
→ board reconstruction
→ FEN generation
→ custom chess engine
```

## Stockfish search depth

The default Stockfish search depth is 15.

It can be changed using:

```bash
python src/main.py --depth 20
```

## Example

```bash
python src/main.py --image tests/assets/chessboard_red2k.jpg --color w
```

The program prints:

- reconstructed chessboard,
- generated FEN,
- custom static evaluation,
- custom engine best move,
- custom engine principal variation,
- Stockfish evaluation,
- Stockfish best move,
- comparison between both engines.

## Tests

Run all tests from the project root:

```bash
pytest -v
```

Tests are divided into:

```text
tests/
├── unit/
├── integration/
├── manual/
└── assets/
```

## Training

Training scripts are located in the `scripts` directory:

```text
scripts/train_corner_detector.py
scripts/train_piece_detector.py
```

Training datasets are not included in the repository because of their size.

Dataset configuration files are stored in the `data` directory.

The project uses data originating from:

- ChessReD / ChessReD2K
- ChessPiecesKaid5 v3

## Evaluation

The `evaluation` directory contains files generated during evaluation of the system.

The evaluation includes:

- chessboard reconstruction results,
- corner detection results,
- geometric corner correction,
- chess piece recognition,
- comparison of the custom chess engine with Stockfish,
- engine execution time measurements.

## Technologies

The project uses:

- Python
- OpenCV
- Ultralytics YOLO
- NumPy
- python-chess
- Stockfish
- pytest