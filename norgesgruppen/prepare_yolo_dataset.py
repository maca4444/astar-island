import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="train/annotations.json")
    parser.add_argument("--images-dir", default="train/images")
    parser.add_argument("--output-dir", default="yolo_dataset")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def coco_to_yolo_bbox(box: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = box
    x_center = (x + w / 2.0) / width
    y_center = (y + h / 2.0) / height
    return x_center, y_center, w / width, h / height


def main() -> None:
    args = parse_args()
    annotations_path = Path(args.annotations)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)

    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations file not found: {annotations_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    random.seed(args.seed)
    data = json.loads(annotations_path.read_text(encoding="utf-8"))

    categories = sorted(data["categories"], key=lambda item: item["id"])
    images = {image["id"]: image for image in data["images"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in data["annotations"]:
        annotations_by_image[annotation["image_id"]].append(annotation)

    image_ids = list(images.keys())
    random.shuffle(image_ids)
    val_count = max(1, int(len(image_ids) * args.val_fraction))
    val_ids = set(image_ids[:val_count])

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for image_id in image_ids:
        image_info = images[image_id]
        split = "val" if image_id in val_ids else "train"

        src_image = images_dir / image_info["file_name"]
        dst_image = output_dir / "images" / split / image_info["file_name"]
        shutil.copy2(src_image, dst_image)

        label_lines = []
        for annotation in annotations_by_image.get(image_id, []):
            x_center, y_center, width, height = coco_to_yolo_bbox(
                annotation["bbox"], image_info["width"], image_info["height"]
            )
            label_lines.append(
                f'{annotation["category_id"]} '
                f"{x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

        label_path = output_dir / "labels" / split / f'{Path(image_info["file_name"]).stem}.txt'
        label_path.write_text("\n".join(label_lines), encoding="utf-8")

    names_block = "\n".join(
        f'  {category["id"]}: {json.dumps(category["name"], ensure_ascii=False)}' for category in categories
    )
    dataset_yaml = (
        f"path: {output_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(categories)}\n"
        f"names:\n{names_block}\n"
    )
    (output_dir / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8")

    print(f"Created YOLO dataset at {output_dir.resolve()}")
    print(f"Train images: {len(image_ids) - len(val_ids)}")
    print(f"Val images: {len(val_ids)}")


if __name__ == "__main__":
    main()
