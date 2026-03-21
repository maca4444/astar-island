import argparse
from pathlib import Path

import torch
from ultralytics import RTDETR


_ORIGINAL_TORCH_LOAD = torch.load


def trusted_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_TORCH_LOAD(*args, **kwargs)


torch.load = trusted_torch_load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an RT-DETR model for NorgesGruppen shelf detection.")
    parser.add_argument("--data", default="yolo_dataset/dataset.yaml")
    parser.add_argument("--model", default="rtdetr-l.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="ngd_rtdetr_l")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model = RTDETR(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        pretrained=True,
        cos_lr=True,
        cache=False,
        patience=20,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        mixup=0.0,
        copy_paste=0.0,
    )


if __name__ == "__main__":
    main()
