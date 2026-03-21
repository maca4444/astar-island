# Local Testing

## What you need

- Python 3.11
- The packages used by your submission environment, at minimum:

```powershell
pip install torch==2.6.0 torchvision==0.21.0 ultralytics==8.1.0 pillow==10.2.0
```

- A trained weights file copied into [`submission`](C:\Users\mia\Documents\astar-island\norgesgruppen\submission) as `model.pt` or `model.onnx`

## Fast smoke test

Run this from [`norgesgruppen`](C:\Users\mia\Documents\astar-island\norgesgruppen):

```powershell
python smoke_test_submission.py --submission-dir submission --images-dir train/images --limit 8
```

For the separate RT-DETR submission path:

```powershell
python smoke_test_submission.py --submission-dir submission_rtdetr --images-dir train/images --limit 8
```

This test:

- runs [`submission/run.py`](C:\Users\mia\Documents\astar-island\norgesgruppen\submission\run.py) on a small image subset
- checks that the script exits successfully
- checks that the output file is valid JSON
- checks that each prediction contains `image_id`, `category_id`, `bbox`, and `score`
- checks that scores are in `[0, 1]` and boxes have non-negative width and height

## Full local run

```powershell
cd submission
python run.py --input ..\train\images --output ..\tmp\predictions.json
```

## Train then export

```powershell
python prepare_yolo_dataset.py
python train_yolov8.py --model yolov8m.pt --epochs 80 --imgsz 1280 --batch 4
python export_submission.py --weights runs\detect\ngd_yolov8m\weights\best.pt --format pt
```

RT-DETR alternative:

```powershell
python prepare_yolo_dataset.py
python train_rtdetr.py --model rtdetr-l.pt --epochs 80 --imgsz 640 --batch 2 --device cpu --workers 0
python export_rtdetr_submission.py --weights runs\detect\ngd_rtdetr_l\weights\best.pt --format pt
```

## Zip for upload

Zip the contents of [`submission`](C:\Users\mia\Documents\astar-island\norgesgruppen\submission), not the folder itself:

```powershell
cd submission
Compress-Archive -Path .\* -DestinationPath ..\submission.zip
```
