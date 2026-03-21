import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert the COCO training set into a YOLOv8 dataset.")
    parser.add_argument("--annotations", default="train/annotations.json")
    parser.add_argument("--images-dir", default="train/images")
    parser.add_argument("--output-dir", default="yolo_dataset")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def coco_to_yolo_bbox(box: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = box
    x_center = (x + (w / 2.0)) / width
    y_center = (y + (h / 2.0)) / height
    return x_center, y_center, w / width, h / height


def write_dataset_yaml(output_dir: Path, category_names: list[str]) -> None:
    names_block = "\n".join(f"  {idx}: {json.dumps(name, ensure_ascii=False)}" for idx, name in enumerate(category_names))
    yaml_text = (
        f"path: {output_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(category_names)}\n"
        f"names:\n{names_block}\n"
    )
    (output_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    annotations_path = Path(args.annotations)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    data = json.loads(annotations_path.read_text(encoding="utf-8"))

    categories = sorted(data["categories"], key=lambda item: item["id"])
    category_names = [category["name"] for category in categories]

    image_records = {image["id"]: image for image in data["images"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in data["annotations"]:
        annotations_by_image[annotation["image_id"]].append(annotation)

    image_ids = sorted(image_records)
    random.shuffle(image_ids)
    val_count = max(1, int(len(image_ids) * args.val_fraction))
    val_ids = set(image_ids[:val_count])

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for image_id in image_ids:
        image = image_records[image_id]
        split = "val" if image_id in val_ids else "train"

        src_image = images_dir / image["file_name"]
        dst_image = output_dir / "images" / split / image["file_name"]
        shutil.copy2(src_image, dst_image)

        label_lines = []
        for annotation in annotations_by_image.get(image_id, []):
            x_center, y_center, width, height = coco_to_yolo_bbox(
                annotation["bbox"], image["width"], image["height"]
            )
            label_lines.append(
                f'{annotation["category_id"]} '
                f"{x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

        label_path = output_dir / "labels" / split / f'{Path(image["file_name"]).stem}.txt'
        label_path.write_text("\n".join(label_lines), encoding="utf-8")

    write_dataset_yaml(output_dir, category_names)

    print(f"Created YOLO dataset at {output_dir.resolve()}")
    print(f"Train images: {len(image_ids) - len(val_ids)}")
    print(f"Val images: {len(val_ids)}")


if __name__ == "__main__":
    main()
