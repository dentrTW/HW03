"""畫測試結果：不同照片條件的分數，以及加強版模型的混淆矩陣。"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT, TEST = Path("results"), Path("dataset_test_variants")
NAMES = ["新鮮蘋果", "新鮮香蕉", "新鮮柳橙", "腐爛蘋果", "腐爛香蕉", "腐爛柳橙", "背景"]


def iou(a, b):
    """兩個框的交集面積 ÷ 聯集面積。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area_a + area_b - w * h)


def read_truth(file, size=640):
    out = []
    for line in file.read_text().splitlines():
        c, x, y, w, h = map(float, line.split())
        out.append((int(c), [(x - w / 2) * size, (y - h / 2) * size,
                             (x + w / 2) * size, (y + h / 2) * size]))
    return out


def confusion(model):
    """列是預測、欄是真實。IoU 至少 0.5 才配對，重疊最多的先配。"""
    m = np.zeros((7, 7), int)
    for f in sorted((TEST / "images/clean").glob("*.png")):
        truth = read_truth(TEST / "labels/clean" / f"{f.stem}.txt")
        result = model.predict(cv2.imread(str(f)), conf=0.25, imgsz=640, verbose=False)[0]
        pred = [(int(b.cls), b.xyxy[0].tolist()) for b in result.boxes]
        pairs = sorted(((iou(p[1], t[1]), i, j) for i, p in enumerate(pred)
                        for j, t in enumerate(truth)), reverse=True)
        used_p, used_t = set(), set()
        for v, i, j in pairs:
            if v >= 0.5 and i not in used_p and j not in used_t:
                m[pred[i][0], truth[j][0]] += 1
                used_p.add(i)
                used_t.add(j)
        for i, p in enumerate(pred):
            if i not in used_p:
                m[p[0], 6] += 1      # 多框的
        for j, t in enumerate(truth):
            if j not in used_t:
                m[6, t[0]] += 1      # 沒找到的
    return m


# 不同照片條件的分數
scores = json.loads((OUT / "test_results.json").read_text())
fig, ax = plt.subplots(figsize=(7, 3.6))
for shift, model, label, color in ((-0.2, "yolov8s", "YOLOv8s", "#9AA5B1"),
                                   (0.2, "yolov8s_robust", "加強版", "#1B8A7A")):
    values = [scores[model][c]["mAP50"] for c in ("clean", "dark", "blur", "noise")]
    ax.bar_label(ax.bar(np.arange(4) + shift, values, 0.38, label=label, color=color), fmt="%.3f")
ax.set_xticks(range(4), ["原圖", "變暗", "模糊", "雜訊"])
ax.set_ylim(0, 1.15)
ax.set_ylabel("mAP50")
ax.legend(ncol=2, loc="upper center", frameon=False)
fig.tight_layout()
fig.savefig(OUT / "conditions.png", dpi=150)

# 混淆矩陣
robust_weights = Path("runs/yolov8s_robust/weights/best.pt")
if not robust_weights.exists():
    robust_weights = Path("weights/yolov8s_robust.pt")
cm = confusion(YOLO(robust_weights))
fig, ax = plt.subplots(figsize=(6, 4.7))
ax.imshow(cm, cmap="Blues")
for i, j in zip(*np.nonzero(cm)):
    ax.text(j, i, cm[i, j], ha="center", va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks(range(7), NAMES, rotation=30, ha="right")
ax.set_yticks(range(7), NAMES)
ax.set_xlabel("真實類別")
ax.set_ylabel("模型預測")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=150)

right = np.trace(cm[:6, :6])
print(f"正確 {right}，類別錯誤 {cm[:6, :6].sum() - right}，多框 {cm[:6, 6].sum()}，沒找到 {cm[6, :6].sum()}")
print("多框的香蕉", cm[1, 6] + cm[4, 6])
