import argparse
from pathlib import Path

import chess
import cv2

from pipeline import ChessVisionPipeline
from chess_logic.evaluator import CustomEvaluator
from chess_engine.stockfish_engine import StockfishAnalyzer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_IMAGE_PATH = PROJECT_ROOT / "tests" / "assets" / "chessboard_red2k.jpg"
DEFAULT_PIECE_MODEL_PATH = PROJECT_ROOT / "models" / "piece_detector" / "best.pt"
DEFAULT_CORNER_MODEL_PATH = PROJECT_ROOT / "models" / "corner_detector" / "best.pt"
DEFAULT_STOCKFISH_PATH = PROJECT_ROOT / "engine" / "stockfish.exe"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chess position recognition and analysis."
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Path to the input chessboard image."
    )

    parser.add_argument(
        "--color",
        choices=["w", "b"],
        default="w",
        help="Side to move: w for white, b for black."
    )

    parser.add_argument(
        "--piece-model",
        type=Path,
        default=DEFAULT_PIECE_MODEL_PATH,
        help="Path to the chess piece detector model."
    )

    parser.add_argument(
        "--corner-model",
        type=Path,
        default=DEFAULT_CORNER_MODEL_PATH,
        help="Path to the chessboard corner detector model."
    )

    parser.add_argument(
        "--stockfish",
        type=Path,
        default=DEFAULT_STOCKFISH_PATH,
        help="Path to the Stockfish executable."
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=15,
        help="Stockfish search depth."
    )

    parser.add_argument(
        "--skip-stockfish",
        action="store_true",
        help="Skip Stockfish analysis and run only the custom analyzer."
    )

    return parser.parse_args()


def resolve_path(path):
    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def print_board(board):
    for row in board:
        print(
            " ".join(
                square if square is not None else "."
                for square in row
            )
        )


def uci_line_to_san(fen, line):
    board = chess.Board(fen)
    san_line = []

    for uci_move in line:
        move = chess.Move.from_uci(uci_move)

        if move not in board.legal_moves:
            break

        san_line.append(board.san(move))
        board.push(move)

    return san_line


def print_custom_analysis(fen, analysis):
    print()
    print("=" * 60)
    print("CUSTOM ENGINE ANALYSIS")
    print("=" * 60)

    print(f"Material: {analysis['material']}")
    print(f"Position: {analysis['position']}")
    print(f"Mobility: {analysis['mobility']}")
    print(f"Pawn structure: {analysis['pawn_structure']}")
    print(f"King safety: {analysis['king_safety']}")
    print(f"Strategic: {analysis['strategic']}")

    print()
    print(f"Static evaluation: {analysis['total'] / 100:+.2f}")
    print(f"Best move (UCI): {analysis['best_move']}")

    if analysis["search_evaluation"] is not None:
        print(
            f"Search evaluation: "
            f"{analysis['search_evaluation'] / 100:+.2f}"
        )

    if analysis["best_line"]:
        san_line = uci_line_to_san(
            fen,
            analysis["best_line"]
        )

        print(
            f"Best line (UCI): "
            f"{' '.join(analysis['best_line'])}"
        )

        print(
            f"Best line (SAN): "
            f"{' '.join(san_line)}"
        )


def print_stockfish_analysis(fen, analysis):
    print()
    print("=" * 60)
    print("STOCKFISH ANALYSIS")
    print("=" * 60)

    if analysis["mate"] is not None:
        print(
            f"Evaluation: "
            f"Mate in {analysis['mate']}"
        )

    elif analysis["score"] is not None:
        print(
            f"Evaluation: "
            f"{analysis['score'] / 100:+.2f}"
        )

    print(f"Depth: {analysis['depth']}")
    print(f"Best move (UCI): {analysis['best_move']}")

    if analysis["best_line"]:
        san_line = uci_line_to_san(
            fen,
            analysis["best_line"]
        )

        print(
            f"Best line (UCI): "
            f"{' '.join(analysis['best_line'])}"
        )

        print(
            f"Best line (SAN): "
            f"{' '.join(san_line)}"
        )


def print_comparison(custom_analysis, stockfish_analysis):
    print()
    print("=" * 60)
    print("COMPARISON")
    print("=" * 60)

    custom_move = custom_analysis["best_move"]
    stockfish_move = stockfish_analysis["best_move"]

    print(f"Custom best move: {custom_move}")
    print(f"Stockfish best move: {stockfish_move}")
    print(f"Same best move: {custom_move == stockfish_move}")

    if (
        custom_analysis["search_evaluation"] is not None
        and stockfish_analysis["score"] is not None
    ):
        print(
            f"Custom search evaluation: "
            f"{custom_analysis['search_evaluation'] / 100:+.2f}"
        )

        print(
            f"Stockfish evaluation: "
            f"{stockfish_analysis['score'] / 100:+.2f}"
        )


def main():
    args = parse_args()

    image_path = resolve_path(args.image)
    piece_model_path = resolve_path(args.piece_model)
    corner_model_path = resolve_path(args.corner_model)
    stockfish_path = resolve_path(args.stockfish)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not piece_model_path.exists():
        raise FileNotFoundError(
            f"Piece detector model not found: "
            f"{piece_model_path}"
        )

    if not corner_model_path.exists():
        raise FileNotFoundError(
            f"Corner detector model not found: "
            f"{corner_model_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not load image: {image_path}"
        )

    print("=" * 60)
    print("CHESS VISION")
    print("=" * 60)
    print(f"Image: {image_path}")
    print(f"Side to move: {args.color}")
    print()

    pipeline = ChessVisionPipeline(
        piece_model_path=piece_model_path,
        corner_model_path=corner_model_path
    )

    result = pipeline.recognize(
        image,
        active_color=args.color
    )

    fen = result["fen"]

    print("=" * 60)
    print("DETECTED POSITION")
    print("=" * 60)

    print_board(result["board"])

    print()
    print("FEN:")
    print(fen)

    custom_evaluator = CustomEvaluator()
    custom_analysis = custom_evaluator.analyze(fen)

    print_custom_analysis(
        fen,
        custom_analysis
    )

    if args.skip_stockfish:
        print()
        print("Stockfish analysis skipped.")
        return

    if not stockfish_path.exists():
        print()
        print("=" * 60)
        print("STOCKFISH NOT FOUND")
        print("=" * 60)
        print(f"Expected path: {stockfish_path}")
        print()
        print("Custom analysis completed successfully.")
        print(
            "To enable Stockfish analysis, place "
            "stockfish.exe in the engine directory "
            "or use --stockfish PATH."
        )
        return

    stockfish = StockfishAnalyzer(
        engine_path=stockfish_path,
        depth=args.depth
    )

    try:
        stockfish_analysis = stockfish.analyze(fen)

        print_stockfish_analysis(
            fen,
            stockfish_analysis
        )

        print_comparison(
            custom_analysis,
            stockfish_analysis
        )

    finally:
        stockfish.close()


if __name__ == "__main__":
    main()