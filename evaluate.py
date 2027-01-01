"""用沒參與訓練的測試集評估模型，並進行香蕉多框 NMS／信心門檻網格調參。

預設執行：
    python evaluate.py               # 跑四條件測試 + 香蕉多框 NMS／信心門檻網格搜尋
    python evaluate.py --only-grid   # 僅執行 NMS／信心門檻網格搜尋（較快）
    python evaluate.py --skip-grid   # 僅執行原本的四條件測試
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from image_ops import add_noise, blur, darken

DATA, TMP, OUT = Path("dataset"), Path("dataset_test_variants"), Path("results")
CONDITIONS = ["clean", "dark", "blur", "noise"]
DEVICE = 0 if torch.cuda.is_available() else "cpu"

BANANA_CLASSES = {1, 4}  # fresh_banana, rotten_banana
DEFAULT_CONF_GRID = [0.25, 0.35, 0.45, 0.55]
DEFAULT_IOU_GRID = [0.30, 0.40, 0.45, 0.55, 0.70]


def imread_unicode(path: str | Path) -> np.ndarray | None:
    """安全讀取影像，支援 Windows 含中文字元之路徑。"""
    file_path = Path(path)
    if not file_path.exists():
        return None
    data = np.fromfile(str(file_path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    """安全儲存影像，支援 Windows 含中文字元之路徑。"""
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def resolve_weights(model_name: str) -> Path | None:
    """優先讀取訓練輸出 runs/，找不到時改讀專案內附的 weights/。"""
    for candidate in (Path(f"runs/{model_name}/weights/best.pt"), Path(f"weights/{model_name}.pt")):
        if candidate.exists():
            return candidate
    return None


def box_iou(a: list[float], b: list[float]) -> float:
    """兩個框的交集面積 ÷ 聯集面積。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    denom = area_a + area_b - w * h
    return (w * h / denom) if denom > 0 else 0.0


def read_truth(file: Path, width: int = 640, height: int | None = None) -> list[tuple[int, list[float]]]:
    """讀取 YOLO 標註並依實際影像寬高還原為 [x1, y1, x2, y2]。"""
    if height is None:
        height = width
    out = []
    for line in file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split()[:5])
        out.append((
            int(c),
            [(x - w / 2) * width, (y - h / 2) * height,
             (x + w / 2) * width, (y + h / 2) * height],
        ))
    return out


def match_predictions(
    pred: list[tuple[int, list[float]]],
    truth: list[tuple[int, list[float]]],
    iou_thresh: float = 0.5,
):
    """貪婪 IoU 配對，回傳 (tp_pairs, cls_err_pairs, fp_indices, fn_indices)。"""
    pairs = sorted(
        ((box_iou(p[1], t[1]), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)),
        reverse=True,
    )
    used_p, used_t = set(), set()
    tp_pairs, cls_err_pairs = [], []
    for v, i, j in pairs:
        if v >= iou_thresh and i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            if pred[i][0] == truth[j][0]:
                tp_pairs.append((i, j, v))
            else:
                cls_err_pairs.append((i, j, v))
    fp_indices = [i for i in range(len(pred)) if i not in used_p]
    fn_indices = [j for j in range(len(truth)) if j not in used_t]
    return tp_pairs, cls_err_pairs, fp_indices, fn_indices


def make_variants():
    """產生變暗、模糊、有雜訊的測試照片，標註框直接沿用。"""
    rng = np.random.default_rng(0)
    if TMP.exists():
        shutil.rmtree(TMP)
    for f in sorted((DATA / "images/test").glob("*.jpg")):
        img = imread_unicode(f)
        if img is None:
            continue
        versions = {
            "clean": img,
            "dark": darken(img, 0.25),
            "blur": blur(img, 6),
            "noise": add_noise(img, 50, rng),
        }
        for name, v in versions.items():
            for kind in ("images", "labels"):
                (TMP / kind / name).mkdir(parents=True, exist_ok=True)
            imwrite_unicode(TMP / "images" / name / f"{f.stem}.png", v)
            shutil.copy(DATA / "labels/test" / f"{f.stem}.txt", TMP / "labels" / name)
    names = (DATA / "data.yaml").read_text(encoding="utf-8").split("names:")[1]
    for name in CONDITIONS:
        folder = (TMP / "images" / name).resolve().as_posix()
        (TMP / f"{name}.yaml").write_text(f"train: {folder}\nval: {folder}\nnames:{names}", encoding="utf-8")


def evaluate(model_name: str, condition: str) -> dict[str, float]:
    weights = resolve_weights(model_name)
    if weights is None:
        raise FileNotFoundError(f"找不到 {model_name} 的權重檔（runs/ 與 weights/ 皆不存在）")
    model = YOLO(weights)
    m = model.val(
        data=str(TMP / f"{condition}.yaml"),
        imgsz=640,
        batch=8,
        device=DEVICE,
        workers=0,
        verbose=False,
        plots=False,
        project=str(Path("runs").resolve()),
        name=f"test_{model_name}_{condition}",
        exist_ok=True,
    )
    return {
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50_95": float(m.box.map),
    }


def _safe_f1(precision: float, recall: float) -> float:
    return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def run_nms_grid_search(
    model_name: str = "yolov8s_robust",
    conf_list: list[float] | None = None,
    iou_list: list[float] | None = None,
    eval_iou: float = 0.5,
) -> dict:
    """在原圖測試集上對 (conf, NMS IoU) 做網格搜尋，量化香蕉多框 (FP) 與 Recall 權衡。"""
    weights = resolve_weights(model_name)
    if weights is None:
        raise FileNotFoundError(f"找不到 {model_name} 的權重檔（runs/ 與 weights/ 皆不存在）")

    clean_img_dir = TMP / "images/clean"
    clean_lbl_dir = TMP / "labels/clean"
    if not clean_img_dir.exists() or not any(clean_img_dir.glob("*.png")):
        make_variants()

    conf_grid = conf_list or DEFAULT_CONF_GRID
    iou_grid = iou_list or DEFAULT_IOU_GRID

    samples = []
    for img_path in sorted(clean_img_dir.glob("*.png")):
        img = imread_unicode(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        truth = read_truth(clean_lbl_dir / f"{img_path.stem}.txt", w, h)
        samples.append((img_path.stem, img, truth))

    model = YOLO(weights)
    records = []

    for conf in conf_grid:
        for nms_iou in iou_grid:
            tp = cls_err = fp_bg = fn_bg = 0
            banana_tp = banana_pred_total = banana_true_total = 0
            banana_fp_bg = banana_fn_bg = 0

            for _, img, truth in samples:
                res = model.predict(
                    img, conf=conf, iou=nms_iou, imgsz=640, device=DEVICE, verbose=False
                )[0]
                pred = [(int(b.cls), b.xyxy[0].tolist()) for b in res.boxes]

                tp_pairs, err_pairs, fp_idx, fn_idx = match_predictions(pred, truth, iou_thresh=eval_iou)
                tp += len(tp_pairs)
                cls_err += len(err_pairs)
                fp_bg += len(fp_idx)
                fn_bg += len(fn_idx)

                banana_pred_total += sum(1 for c, _ in pred if c in BANANA_CLASSES)
                banana_true_total += sum(1 for c, _ in truth if c in BANANA_CLASSES)
                banana_tp += sum(1 for i, _, _ in tp_pairs if pred[i][0] in BANANA_CLASSES)
                banana_fp_bg += sum(1 for i in fp_idx if pred[i][0] in BANANA_CLASSES)
                banana_fn_bg += sum(1 for j in fn_idx if truth[j][0] in BANANA_CLASSES)

            pred_total = tp + cls_err + fp_bg
            true_total = tp + cls_err + fn_bg
            precision = (tp / pred_total) if pred_total else 0.0
            recall = (tp / true_total) if true_total else 0.0
            f1 = _safe_f1(precision, recall)

            b_prec = (banana_tp / banana_pred_total) if banana_pred_total else 0.0
            b_rec = (banana_tp / banana_true_total) if banana_true_total else 0.0
            b_f1 = _safe_f1(b_prec, b_rec)
            b_fp_share = (banana_fp_bg / fp_bg) if fp_bg else 0.0

            records.append({
                "conf": round(float(conf), 2),
                "nms_iou": round(float(nms_iou), 2),
                "tp": tp,
                "cls_err": cls_err,
                "fp_bg": fp_bg,
                "fn_bg": fn_bg,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "banana_tp": banana_tp,
                "banana_fp_bg": banana_fp_bg,
                "banana_fn_bg": banana_fn_bg,
                "banana_precision": round(b_prec, 4),
                "banana_recall": round(b_rec, 4),
                "banana_f1": round(b_f1, 4),
                "banana_fp_share": round(b_fp_share, 4),
            })

    best_overall = max(records, key=lambda r: (r["f1"], -r["fp_bg"], r["recall"]))
    best_banana = max(records, key=lambda r: (r["banana_f1"], -r["banana_fp_bg"], r["f1"]))
    baseline = next((r for r in records if r["conf"] == 0.25 and r["nms_iou"] == 0.70), records[0])
    app_default = next((r for r in records if r["conf"] == 0.45 and r["nms_iou"] == 0.45), None)

    payload = {
        "model": model_name,
        "eval_iou_thresh": eval_iou,
        "num_images": len(samples),
        "conf_grid": conf_grid,
        "iou_grid": iou_grid,
        "baseline": baseline,
        "app_default": app_default,
        "best_overall": best_overall,
        "best_banana": best_banana,
        "records": records,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "nms_grid_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="評估水果偵測模型並進行香蕉 NMS／信心門檻調參")
    ap.add_argument("--only-grid", action="store_true", help="僅執行香蕉 NMS／信心門檻網格搜尋")
    ap.add_argument("--skip-grid", action="store_true", help="跳過 NMS／信心門檻網格搜尋")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)

    if not args.only_grid:
        make_variants()
        results = {}
        if resolve_weights("yolov5n") is not None:
            results["yolov5n"] = {"clean": evaluate("yolov5n", "clean")}
        for model_name in ("yolov8s", "yolov8s_robust"):
            if resolve_weights(model_name) is not None:
                results[model_name] = {c: evaluate(model_name, c) for c in CONDITIONS}
        (OUT / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        for model, tests in results.items():
            for c, r in tests.items():
                print(
                    f"{model:15} {c:6} P={r['precision']:.3f} R={r['recall']:.3f} "
                    f"mAP50={r['mAP50']:.3f} mAP50-95={r['mAP50_95']:.3f}"
                )

    if not args.skip_grid:
        grid = run_nms_grid_search("yolov8s_robust")
        base = grid["baseline"]
        best = grid["best_banana"]
        print("\n=== 香蕉多框 NMS / 信心門檻網格搜尋摘要（原圖測試集）===")
        print(
            f"對照基準 (conf={base['conf']:.2f}, iou={base['nms_iou']:.2f}): "
            f"整體 F1={base['f1']:.3f} (FP={base['fp_bg']}, FN={base['fn_bg']})｜"
            f"香蕉 F1={base['banana_f1']:.3f} (香蕉FP={base['banana_fp_bg']}, 香蕉FN={base['banana_fn_bg']})"
        )
        print(
            f"最佳建議 (conf={best['conf']:.2f}, iou={best['nms_iou']:.2f}): "
            f"整體 F1={best['f1']:.3f} (FP={best['fp_bg']}, FN={best['fn_bg']})｜"
            f"香蕉 F1={best['banana_f1']:.3f} (香蕉FP={best['banana_fp_bg']}, 香蕉FN={best['banana_fn_bg']})"
        )
