"""訓練三個模型，都從 COCO 預訓練權重開始。

yolov5n        ：最小的模型，用來比較
yolov8s        ：主要模型
yolov8s_robust ：同樣是 YOLOv8s，但訓練照片加入變暗、模糊、雜訊
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

RUNS = {
    "yolov5n": ("yolov5nu.pt", "dataset/data.yaml"),
    "yolov8s": ("yolov8s.pt", "dataset/data.yaml"),
    "yolov8s_robust": ("yolov8s.pt", "dataset_robust/data.yaml"),
}

if __name__ == "__main__":
    default_device = 0 if torch.cuda.is_available() else "cpu"
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=RUNS, help="只訓練其中一個")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default=default_device, help="推論/訓練裝置（預設自動偵測 GPU 或 CPU）")
    args = ap.parse_args()

    for name, (weights, data) in RUNS.items():
        if args.only and name != args.only:
            continue
        YOLO(weights).train(
            data=data,
            epochs=args.epochs,   # 最多訓練 30 輪
            patience=10,          # 驗證分數連續 10 輪沒進步就提早停止
            batch=16,             # 每次看 16 張照片再更新模型
            imgsz=640,
            degrees=15,           # 隨機旋轉 ±15 度
            hsv_v=0.4,            # 隨機改變亮度
            seed=42, workers=4, device=args.device, cache="ram",
            project=str(Path("runs").resolve()), name=name, exist_ok=True,
        )
