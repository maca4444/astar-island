import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from ultralytics import RTDETR


DEFAULT_CONFIG = {
    "weights": "model.pt",
    "imgsz": 640,
    "conf": 0.20,
    "iou": 0.50,
    "max_det": 300,
    "model_type": "rtdetr",
}
VALID_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_config(root: Path) -> dict:
    config_path = root / "model_config.json"
    if config_path.exists():
        return DEFAULT_CONFIG | json.loads(config_path.read_text(encoding="utf-8"))
    return dict(DEFAULT_CONFIG)


def resolve_weights(root: Path, configured_name: str) -> Path:
    configured_path = root / configured_name
    if configured_path.exists():
        return configured_path

    candidates = [
        root / "model.pt",
        root / "best.pt",
        root / "model.onnx",
        root / "best.onnx",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No weights file found next to run.py. Expected one of: "
        "model.pt, best.pt, model.onnx, best.onnx."
    )


def iter_images(input_dir: Path) -> list[Path]:
    return sorted(
        path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in VALID_SUFFIXES
    )


def parse_image_id(image_path: Path) -> int:
    return int(image_path.stem.split("_")[-1])


def clamp_bbox(xyxy: list[float], image_width: int, image_height: int) -> list[float]:
    x1, y1, x2, y2 = xyxy
    x1 = max(0.0, min(float(x1), float(image_width)))
    y1 = max(0.0, min(float(y1), float(image_height)))
    x2 = max(0.0, min(float(x2), float(image_width)))
    y2 = max(0.0, min(float(y2), float(image_height)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def detection_to_record(
    image_id: int,
    xyxy: list[float],
    category_id: int,
    score: float,
    image_width: int,
    image_height: int,
) -> dict:
    x1, y1, x2, y2 = clamp_bbox(xyxy, image_width, image_height)
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return {
        "image_id": image_id,
        "category_id": int(category_id),
        "bbox": [
            round(x1, 1),
            round(y1, 1),
            round(width, 1),
            round(height, 1),
        ],
        "score": round(float(score), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    config = load_config(root)
    weights_path = resolve_weights(root, config["weights"])
    input_dir = Path(args.input)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {args.input}")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = RTDETR(str(weights_path))
    predictions = []

    for image_path in iter_images(input_dir):
        image_id = parse_image_id(image_path)
        with Image.open(image_path) as image:
            image_width, image_height = image.size

        results = model.predict(
            source=str(image_path),
            device=device,
            imgsz=int(config["imgsz"]),
            conf=float(config["conf"]),
            iou=float(config["iou"]),
            max_det=int(config["max_det"]),
            verbose=False,
        )

        for result in results:
            if result.boxes is None:
                continue

            xyxy_boxes = result.boxes.xyxy.tolist()
            class_ids = result.boxes.cls.tolist()
            confidences = result.boxes.conf.tolist()

            for xyxy, category_id, score in zip(xyxy_boxes, class_ids, confidences):
                predictions.append(
                    detection_to_record(
                        image_id,
                        xyxy,
                        category_id,
                        score,
                        image_width,
                        image_height,
                    )
                )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(predictions), encoding="utf-8")


if __name__ == "__main__":
    main()
