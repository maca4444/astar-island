import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO


_ORIGINAL_TORCH_LOAD = torch.load


def trusted_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_TORCH_LOAD(*args, **kwargs)


torch.load = trusted_torch_load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO("yolov8n.pt")
    predictions = []

    for img in sorted(Path(args.input).iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        image_id = int(img.stem.split("_")[-1])
        results = model(str(img), device=device, verbose=False)
        for result in results:
            if result.boxes is None:
                continue
            for index in range(len(result.boxes)):
                x1, y1, x2, y2 = result.boxes.xyxy[index].tolist()
                predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": int(result.boxes.cls[index].item()),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                        "score": round(float(result.boxes.conf[index].item()), 3),
                    }
                )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(predictions), encoding="utf-8")


if __name__ == "__main__":
    main()
