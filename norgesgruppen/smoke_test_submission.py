import argparse
import json
import subprocess
import sys
from pathlib import Path


VALID_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local smoke test for the NorgesGruppen submission.")
    parser.add_argument("--submission-dir", default="submission")
    parser.add_argument("--images-dir", default="train/images")
    parser.add_argument("--output", default="tmp/smoke_predictions.json")
    parser.add_argument("--limit", type=int, default=8)
    return parser.parse_args()


def collect_sample_images(images_dir: Path, limit: int) -> list[Path]:
    images = sorted(
        path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in VALID_IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"No test images found in {images_dir}")
    return images[:limit]


def validate_predictions(predictions: list[dict], image_ids: set[int]) -> None:
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, dict):
            raise TypeError(f"Prediction #{index} is not an object")

        required_keys = {"image_id", "category_id", "bbox", "score"}
        missing = required_keys - prediction.keys()
        if missing:
            raise KeyError(f"Prediction #{index} is missing keys: {sorted(missing)}")

        image_id = prediction["image_id"]
        category_id = prediction["category_id"]
        bbox = prediction["bbox"]
        score = prediction["score"]

        if image_id not in image_ids:
            raise ValueError(f"Prediction #{index} has unexpected image_id {image_id}")
        if not isinstance(category_id, int):
            raise TypeError(f"Prediction #{index} category_id must be an int")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise TypeError(f"Prediction #{index} bbox must be a 4-item list")
        if any(not isinstance(value, (int, float)) for value in bbox):
            raise TypeError(f"Prediction #{index} bbox must contain only numbers")
        if bbox[2] < 0 or bbox[3] < 0:
            raise ValueError(f"Prediction #{index} has negative bbox width or height")
        if not isinstance(score, (int, float)) or not 0.0 <= float(score) <= 1.0:
            raise ValueError(f"Prediction #{index} score must be in [0, 1]")


def main() -> None:
    args = parse_args()
    submission_dir = Path(args.submission_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    output_path = Path(args.output).resolve()

    run_script = submission_dir / "run.py"
    if not run_script.exists():
        raise FileNotFoundError(f"run.py not found: {run_script}")

    sample_images = collect_sample_images(images_dir, args.limit)
    sample_image_ids = {int(path.stem.split("_")[-1]) for path in sample_images}

    temp_dir = output_path.parent / "smoke_inputs"
    temp_dir.mkdir(parents=True, exist_ok=True)
    for image_path in sample_images:
        target = temp_dir / image_path.name
        target.write_bytes(image_path.read_bytes())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(run_script), "--input", str(temp_dir), "--output", str(output_path)]
    result = subprocess.run(command, check=False, capture_output=True, text=True)

    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(result.returncode)

    predictions = json.loads(output_path.read_text(encoding="utf-8"))
    if not isinstance(predictions, list):
        raise TypeError("Predictions output is not a JSON array")

    validate_predictions(predictions, sample_image_ids)

    print(f"Smoke test passed for {len(sample_images)} images")
    print(f"Predictions written to {output_path}")
    print(f"Prediction count: {len(predictions)}")


if __name__ == "__main__":
    main()
