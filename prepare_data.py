"""整理 Roboflow 已標框的資料集。

1. 把少數多邊形標註轉成一般的 YOLO 邊界框
2. 移除沒有標框的影像（抽查發現圖中其實有水果，只是漏標）
3. 移除和測試集／驗證集太像的影像，避免資料洩漏
4. 另外產生「退化增強」訓練集，用來訓練加強版模型
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from image_ops import add_noise, blur, darken, imread_unicode, imwrite_unicode

NAMES = ["fresh_apple", "fresh_banana", "fresh_orange",
         "rotten_apple", "rotten_banana", "rotten_orange"]
SIMILAR = 22   # 平均像素差小於這個值，就當成重複影像（看圖後決定）


def read_boxes(label_file):
    """讀標註，全部轉成 (類別, 中心x, 中心y, 寬, 高)。"""
    boxes = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        cls, v = int(parts[0]), [float(x) for x in parts[1:]]
        if len(v) > 4:                       # 多邊形：取最小外接矩形
            xs, ys = v[0::2], v[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            v = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        boxes.append((cls, *v))
    return boxes


def thumbnail(img):
    """切掉黑邊後縮成 32x32，用來比較兩張圖像不像。"""
    mask = img.max(axis=2) > 12
    rows = np.where(mask.mean(axis=1) > 0.5)[0]
    cols = np.where(mask.mean(axis=0) > 0.5)[0]
    if len(rows) > 50 and len(cols) > 50:
        img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Roboflow 解壓縮後的資料夾")
    ap.add_argument("--out", default="dataset")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} 已存在，請先移走，避免新舊資料混在一起")

    report = {"original_images": {}, "removed_no_box": {}, "removed_similar": {}}
    data = {}
    for split in ("test", "valid", "train"):
        items, no_box = [], 0
        for f in sorted((src / split / "images").glob("*.jpg")):
            boxes = read_boxes(src / split / "labels" / (f.stem + ".txt"))
            if not boxes:
                no_box += 1
                continue
            img = imread_unicode(f)
            if img is None:
                continue
            # 檔名 .rf. 前面相同，代表來自同一張原圖
            items.append({"group": f.name.split(".rf.")[0], "img": img,
                          "boxes": boxes, "thumb": thumbnail(img)})
        report["original_images"][split] = len(items) + no_box
        report["removed_no_box"][split] = no_box
        data[split] = items

    # 測試集不動；驗證集和測試集比，訓練集和兩者比
    for split, refs in (("valid", ["test"]), ("train", ["test", "valid"])):
        ref = np.array([i["thumb"] for r in refs for i in data[r]])
        bad = {i["group"] for i in data[split]
               if np.abs(ref - i["thumb"]).mean(axis=(1, 2, 3)).min() < SIMILAR}
        before = len(data[split])
        data[split] = [i for i in data[split] if i["group"] not in bad]
        report["removed_similar"][split] = before - len(data[split])

    def save(folder, split, name, img, boxes):
        for kind in ("images", "labels"):
            (folder / kind / split).mkdir(parents=True, exist_ok=True)
        imwrite_unicode(folder / "images" / split / f"{name}.jpg", img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        text = "".join(f"{b[0]} " + " ".join(f"{x:.6f}" for x in b[1:]) + "\n" for b in boxes)
        (folder / "labels" / split / f"{name}.txt").write_text(text)

    rng, nrng = random.Random(42), np.random.default_rng(42)
    robust = out.with_name(out.name + "_robust")
    copies = defaultdict(int)
    report["final_images"], report["final_boxes"] = {}, {}
    for split, items in data.items():
        for n, it in enumerate(items):
            name = f"{split}_{n:04d}"
            save(out, split, name, it["img"], it["boxes"])
            if split != "train":
                continue
            # 每張原圖有 3 個變化版：第 1 個保留，其餘隨機加一種退化
            img = it["img"]
            if copies[it["group"]] > 0:
                kind = rng.choice(["dark", "blur", "noise"])
                if kind == "dark":
                    img = darken(img, rng.uniform(0.2, 0.6))
                elif kind == "blur":
                    img = blur(img, rng.uniform(2, 7))
                else:
                    img = add_noise(img, rng.uniform(20, 60), nrng)
            copies[it["group"]] += 1
            save(robust, "train", name, img, it["boxes"])
        count = Counter(NAMES[b[0]] for i in items for b in i["boxes"])
        report["final_images"][split] = len(items)
        report["final_boxes"][split] = {k: count[k] for k in NAMES}
    report["train_original_photos"] = len(copies)

    names = "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    val_test = f"val: {(out / 'images/valid').resolve().as_posix()}\n" \
               f"test: {(out / 'images/test').resolve().as_posix()}\n"
    for folder in (out, robust):
        (folder / "data.yaml").write_text(
            f"train: {(folder / 'images/train').resolve().as_posix()}\n" + val_test + names)
    Path("results").mkdir(exist_ok=True)
    text = json.dumps(report, indent=2)
    Path("results/dataset_report.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
