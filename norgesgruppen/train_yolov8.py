import argparse
from pathlib import Path

from ultralytics import YOLO

# Parser
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 model for NorgesGruppen shelf detection.")
    parser.add_argument("--data", default="yolo_dataset/dataset.yaml")
    parser.add_argument("--model", default="yolov8m.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="ngd_yolov8m")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model = YOLO(args.model)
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
        close_mosaic=10,
        patience=20,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        mixup=0.0,
        copy_paste=0.0,
    )


if __name__ == "__main__":
    main()
