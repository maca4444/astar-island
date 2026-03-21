import argparse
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
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", default="submission/model.onnx")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    model = YOLO(str(weights_path))
    exported_path = Path(model.export(format="onnx", imgsz=args.imgsz, opset=17))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(exported_path.read_bytes())


if __name__ == "__main__":
    main()
