import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import RTDETR


_ORIGINAL_TORCH_LOAD = torch.load


def trusted_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_TORCH_LOAD(*args, **kwargs)


torch.load = trusted_torch_load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Populate submission_rtdetr/ with trained RT-DETR weights.")
    parser.add_argument("--weights", required=True, help="Path to a trained RT-DETR .pt checkpoint.")
    parser.add_argument("--submission-dir", default="submission_rtdetr")
    parser.add_argument("--format", choices=("pt", "onnx"), default="pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--half", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights)
    submission_dir = Path(args.submission_dir)
    submission_dir.mkdir(parents=True, exist_ok=True)

    model_output_name = "model.pt"
    if args.format == "pt":
        shutil.copy2(weights_path, submission_dir / model_output_name)
    else:
        model = RTDETR(str(weights_path))
        export_result = model.export(format="onnx", imgsz=args.imgsz, opset=17, half=args.half)
        exported_path = Path(export_result)
        model_output_name = "model.onnx"
        shutil.copy2(exported_path, submission_dir / model_output_name)

    config = {
        "weights": model_output_name,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "model_type": "rtdetr",
    }
    (submission_dir / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"RT-DETR submission assets ready in {submission_dir.resolve()}")
    print(f"Weights: {model_output_name}")


if __name__ == "__main__":
    main()
