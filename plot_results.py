"""畫測試結果：不同照片條件分數、混淆矩陣、香蕉 NMS 權衡曲線與錯誤案例對比圖。

執行：python plot_results.py
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("results")
TEST = Path("dataset_test_variants")
FAILURE_DIR = OUT / "failure_cases"

NAMES = ["新鮮蘋果", "新鮮香蕉", "新鮮柳橙", "腐爛蘋果", "腐爛香蕉", "腐爛柳橙", "背景"]
SHORT_ASCII = ["F-App", "F-Ban", "F-Org", "R-App", "R-Ban", "R-Org"]
BANANA_CLASSES = {1, 4}


def imread_unicode(path: str | Path) -> np.ndarray | None:
    """安全讀取影像，支援 Windows 含中文字元之路徑。"""
    file_path = Path(path)
    if not file_path.exists():
        return None
    data = np.fromfile(str(file_path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, img: np.ndarray, quality: int = 92) -> bool:
    """安全寫出影像，支援 Windows 含中文字元之路徑。"""
    ext = path.suffix or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def _load_cjk_font(size: int = 16):
    candidates = [
        Path("C:/Windows/Fonts/msjhbd.ttc"),
        Path("C:/Windows/Fonts/msjh.ttc"),
        Path("C:/Windows/Fonts/kaiu.ttf"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/NotoSansCJK-Regular.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return None


def iou(a, b) -> float:
    """兩個框的交集面積 ÷ 聯集面積。"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    denom = area_a + area_b - w * h
    return (w * h / denom) if denom > 0 else 0.0


def read_truth(file: str | Path, width: int = 640, height: int | None = None) -> list[tuple[int, list[float]]]:
    """讀取 YOLO 標註檔並依影像實際寬高還原成像素座標 [x1, y1, x2, y2]。

    保留單一尺寸呼叫相容性：read_truth(path, 640) 等同 width=640, height=640。
    """
    if height is None:
        height = width
    out = []
    for line in Path(file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split()[:5])
        out.append((
            int(c),
            [(x - w / 2) * width, (y - h / 2) * height,
             (x + w / 2) * width, (y + h / 2) * height],
        ))
    return out


def match_detections(pred, truth, iou_thresh: float = 0.5):
    """貪婪 IoU 配對，回傳 (tp_pairs, cls_err_pairs, fp_indices, fn_indices)。

    pred 元素可為 (cls, xyxy) 或 (cls, xyxy, conf)。
    """
    pairs = sorted(
        ((iou(p[1], t[1]), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)),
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


def confusion(model, conf: float = 0.25, nms_iou: float = 0.70, iou_thresh: float = 0.50) -> np.ndarray:
    """列是預測、欄是真實。IoU 至少 iou_thresh 才配對，重疊最多的先配。"""
    m = np.zeros((7, 7), int)
    for f in sorted((TEST / "images/clean").glob("*.png")):
        img = imread_unicode(f)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        truth = read_truth(TEST / "labels/clean" / f"{f.stem}.txt", img_w, img_h)
        result = model.predict(img, conf=conf, iou=nms_iou, imgsz=640, verbose=False)[0]
        pred = [(int(b.cls), b.xyxy[0].tolist()) for b in result.boxes]
        tp_pairs, cls_err_pairs, fp_idx, fn_idx = match_detections(pred, truth, iou_thresh=iou_thresh)

        for i, j, _ in tp_pairs:
            m[pred[i][0], truth[j][0]] += 1
        for i, j, _ in cls_err_pairs:
            m[pred[i][0], truth[j][0]] += 1
        for i in fp_idx:
            m[pred[i][0], 6] += 1  # 多框（背景誤判）
        for j in fn_idx:
            m[6, truth[j][0]] += 1  # 漏框（沒找到）
    return m


def plot_conditions():
    """繪製不同照片條件的 mAP50 長條圖。"""
    scores = json.loads((OUT / "test_results.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for shift, model, label, color in (
        (-0.2, "yolov8s", "一般版 YOLOv8s", "#9AA5B1"),
        (0.2, "yolov8s_robust", "加強版 YOLOv8s", "#1B8A7A"),
    ):
        values = [scores[model][c]["mAP50"] for c in ("clean", "dark", "blur", "noise")]
        ax.bar_label(ax.bar(np.arange(4) + shift, values, 0.38, label=label, color=color), fmt="%.3f")
    ax.set_xticks(range(4), ["原圖", "變暗", "模糊", "雜訊"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("mAP50")
    ax.set_title("不同拍照條件下之測試集 mAP50 比較")
    ax.legend(ncol=2, loc="upper center", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "conditions.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(model, conf: float = 0.25, nms_iou: float = 0.70, iou_thresh: float = 0.50) -> np.ndarray:
    """繪製並儲存混淆矩陣，於標題清楚標示評估門檻。"""
    cm = confusion(model, conf=conf, nms_iou=nms_iou, iou_thresh=iou_thresh)
    fig, ax = plt.subplots(figsize=(6.4, 5.1))
    ax.imshow(cm, cmap="Blues")
    for i, j in zip(*np.nonzero(cm)):
        ax.text(
            j, i, cm[i, j], ha="center", va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )
    ax.set_xticks(range(7), NAMES, rotation=30, ha="right")
    ax.set_yticks(range(7), NAMES)
    ax.set_xlabel("真實類別")
    ax.set_ylabel("模型預測")
    ax.set_title(f"加強版 YOLOv8s 混淆矩陣（原圖｜conf={conf:.2f}, NMS IoU={nms_iou:.2f}, 配對 IoU≥{iou_thresh:.2f}）", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return cm


def plot_nms_tradeoff() -> bool:
    """讀取 results/nms_grid_results.json，繪製香蕉多框 (FP) 與 Recall/Precision 權衡圖。"""
    grid_path = OUT / "nms_grid_results.json"
    if not grid_path.exists():
        print("略過香蕉 NMS 權衡圖：找不到 results/nms_grid_results.json（請先執行 python evaluate.py）")
        return False

    data = json.loads(grid_path.read_text(encoding="utf-8"))
    records = data.get("records", [])
    if not records:
        return False

    conf_values = sorted({r["conf"] for r in records})
    palette = ["#EF4444", "#F59E0B", "#10B981", "#3B82F6", "#8B5CF6"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # 左圖：香蕉多框數 (FP) vs NMS IoU
    ax = axes[0]
    for idx, conf_val in enumerate(conf_values):
        sub = sorted((r for r in records if r["conf"] == conf_val), key=lambda x: x["nms_iou"])
        xs = [r["nms_iou"] for r in sub]
        ys = [r["banana_fp_bg"] for r in sub]
        color = palette[idx % len(palette)]
        ax.plot(xs, ys, marker="o", linewidth=2, color=color, label=f"conf={conf_val:.2f}")
        for x, y in zip(xs, ys):
            ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8, color=color)

    best_b = data.get("best_banana")
    if best_b:
        ax.scatter(
            [best_b["nms_iou"]], [best_b["banana_fp_bg"]],
            marker="*", s=200, color="#111827", zorder=6,
            label=f"最佳香蕉 F1 (conf={best_b['conf']:.2f}, iou={best_b['nms_iou']:.2f})",
        )
    ax.set_title("香蕉多框數（背景 FP）隨 NMS IoU 與信心門檻變化")
    ax.set_xlabel("NMS IoU 門檻")
    ax.set_ylabel("香蕉背景多框數 (FP)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)

    # 右圖：香蕉 Precision vs Recall 權衡曲線
    ax2 = axes[1]
    for idx, conf_val in enumerate(conf_values):
        sub = sorted((r for r in records if r["conf"] == conf_val), key=lambda x: x["nms_iou"])
        recs = [r["banana_recall"] for r in sub]
        precs = [r["banana_precision"] for r in sub]
        color = palette[idx % len(palette)]
        ax2.plot(recs, precs, marker="o", linewidth=2, color=color, label=f"conf={conf_val:.2f}")
        for r in sub:
            ax2.annotate(
                f"{r['nms_iou']:.2f}", (r["banana_recall"], r["banana_precision"]),
                textcoords="offset points", xytext=(4, 3), fontsize=7.5, color=color,
            )

    if best_b:
        ax2.scatter(
            [best_b["banana_recall"]], [best_b["banana_precision"]],
            marker="*", s=220, color="#111827", zorder=6,
            label=f"最佳 F1={best_b['banana_f1']:.3f}",
        )
    ax2.set_title("香蕉 Precision vs. Recall 權衡（點旁數字為 NMS IoU）")
    ax2.set_xlabel("香蕉 Recall")
    ax2.set_ylabel("香蕉 Precision")
    ax2.set_xlim(max(0.0, min(r["banana_recall"] for r in records) - 0.05), 1.02)
    ax2.set_ylim(max(0.0, min(r["banana_precision"] for r in records) - 0.05), 1.02)
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(OUT / "banana_nms_tradeoff.png", dpi=150)
    plt.close(fig)
    return True


def _draw_error_panel(img_bgr: np.ndarray, pred, truth, title: str, iou_thresh: float = 0.5) -> np.ndarray:
    """將單張圖的 TP（綠）、FP 多框（紅）、類別誤判（橘）、FN 漏框（紫）畫在同一張圖上並加上標頭。"""
    tp_pairs, cls_err_pairs, fp_idx, fn_idx = match_detections(pred, truth, iou_thresh=iou_thresh)
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]

    header_h = 40
    panel = np.full((h + header_h, w, 3), (30, 35, 42), dtype=np.uint8)
    panel[header_h:, :] = canvas

    font_title = _load_cjk_font(16)
    font_box = _load_cjk_font(14)

    if font_title is not None:
        pil_img = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        drawer = ImageDraw.Draw(pil_img)
        drawer.text((10, 10), title, font=font_title, fill=(255, 255, 255))

        def draw_labeled_box(xyxy, color_rgb, text, width_px=2):
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            y1 += header_h
            y2 += header_h
            drawer.rectangle([x1, y1, x2, y2], outline=color_rgb, width=width_px)
            tb = drawer.textbbox((0, 0), text, font=font_box)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            top = max(header_h, y1 - th - 6)
            left = max(0, min(x1, w - tw - 8))
            drawer.rectangle([left, top, min(w, left + tw + 8), top + th + 6], fill=color_rgb)
            drawer.text((left + 4, top + 3 - tb[1]), text, font=font_box, fill=(255, 255, 255))

        for i, _, _ in tp_pairs:
            cls_id, xyxy, score = pred[i]
            draw_labeled_box(xyxy, (34, 150, 68), f"TP {NAMES[cls_id]} {score:.2f}", width_px=2)
        for i, j, _ in cls_err_pairs:
            cls_id, xyxy, score = pred[i]
            true_id = truth[j][0]
            draw_labeled_box(xyxy, (230, 126, 34), f"誤判:{NAMES[cls_id]}→實:{NAMES[true_id]}", width_px=3)
        for i in fp_idx:
            cls_id, xyxy, score = pred[i]
            draw_labeled_box(xyxy, (220, 38, 38), f"FP多框 {NAMES[cls_id]} {score:.2f}", width_px=3)
        for j in fn_idx:
            true_id, xyxy = truth[j]
            draw_labeled_box(xyxy, (147, 51, 234), f"FN漏框 {NAMES[true_id]}", width_px=3)

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 無中文字型時退回 OpenCV 英文標註
    cv2.putText(panel, title.encode("ascii", "ignore").decode() or "Comparison",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def draw_cv_box(xyxy, color_bgr, text, thickness=2):
        x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
        y1 += header_h
        y2 += header_h
        cv2.rectangle(panel, (x1, y1), (x2, y2), color_bgr, thickness)
        cv2.putText(panel, text, (max(0, x1), max(header_h + 15, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color_bgr, 2)

    for i, _, _ in tp_pairs:
        cls_id, xyxy, score = pred[i]
        draw_cv_box(xyxy, (68, 150, 34), f"TP {SHORT_ASCII[cls_id]} {score:.2f}", 2)
    for i, j, _ in cls_err_pairs:
        cls_id, xyxy, _ = pred[i]
        draw_cv_box(xyxy, (34, 126, 230), f"CLS {SHORT_ASCII[cls_id]}!=GT:{SHORT_ASCII[truth[j][0]]}", 3)
    for i in fp_idx:
        cls_id, xyxy, score = pred[i]
        draw_cv_box(xyxy, (38, 38, 220), f"FP {SHORT_ASCII[cls_id]} {score:.2f}", 3)
    for j in fn_idx:
        true_id, xyxy = truth[j]
        draw_cv_box(xyxy, (234, 51, 147), f"FN {SHORT_ASCII[true_id]}", 3)
    return panel


def export_failure_cases(
    model,
    base_conf: float = 0.25,
    base_iou: float = 0.70,
    tuned_conf: float | None = None,
    tuned_iou: float | None = None,
    iou_thresh: float = 0.50,
    max_cases: int = 8,
) -> dict:
    """匯出測試集代表性錯誤案例（多框 FP / 漏框 FN / 類別混淆 CLS），並製作調參前後對比圖。"""
    if tuned_conf is None or tuned_iou is None:
        grid_path = OUT / "nms_grid_results.json"
        if grid_path.exists():
            best = json.loads(grid_path.read_text(encoding="utf-8")).get("best_banana", {})
            tuned_conf = float(best.get("conf", 0.45))
            tuned_iou = float(best.get("nms_iou", 0.45))
        else:
            tuned_conf, tuned_iou = 0.45, 0.45

    FAILURE_DIR.mkdir(parents=True, exist_ok=True)
    for old_img in FAILURE_DIR.glob("*_compare.jpg"):
        old_img.unlink(missing_ok=True)

    candidates = []
    totals_base = {"fp": 0, "fn": 0, "cls": 0, "banana_fp": 0}
    totals_tuned = {"fp": 0, "fn": 0, "cls": 0, "banana_fp": 0}

    for f in sorted((TEST / "images/clean").glob("*.png")):
        img = imread_unicode(f)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        truth = read_truth(TEST / "labels/clean" / f"{f.stem}.txt", img_w, img_h)

        res_b = model.predict(img, conf=base_conf, iou=base_iou, imgsz=640, verbose=False)[0]
        pred_b = [(int(b.cls), b.xyxy[0].tolist(), float(b.conf)) for b in res_b.boxes]
        _, err_b, fp_b, fn_b = match_detections(pred_b, truth, iou_thresh=iou_thresh)

        res_t = model.predict(img, conf=tuned_conf, iou=tuned_iou, imgsz=640, verbose=False)[0]
        pred_t = [(int(b.cls), b.xyxy[0].tolist(), float(b.conf)) for b in res_t.boxes]
        _, err_t, fp_t, fn_t = match_detections(pred_t, truth, iou_thresh=iou_thresh)

        b_banana_fp = sum(1 for i in fp_b if pred_b[i][0] in BANANA_CLASSES)
        t_banana_fp = sum(1 for i in fp_t if pred_t[i][0] in BANANA_CLASSES)

        totals_base["fp"] += len(fp_b)
        totals_base["fn"] += len(fn_b)
        totals_base["cls"] += len(err_b)
        totals_base["banana_fp"] += b_banana_fp

        totals_tuned["fp"] += len(fp_t)
        totals_tuned["fn"] += len(fn_t)
        totals_tuned["cls"] += len(err_t)
        totals_tuned["banana_fp"] += t_banana_fp

        if not (fp_b or fn_b or err_b):
            continue

        err_types = []
        if fp_b:
            err_types.append("FP")
        if fn_b:
            err_types.append("FN")
        if err_b:
            err_types.append("CLS")

        candidates.append({
            "stem": f.stem,
            "img": img,
            "truth": truth,
            "pred_b": pred_b,
            "pred_t": pred_t,
            "error_types": err_types,
            "base_fp": len(fp_b),
            "base_fn": len(fn_b),
            "base_cls": len(err_b),
            "base_banana_fp": b_banana_fp,
            "tuned_fp": len(fp_t),
            "tuned_fn": len(fn_t),
            "tuned_cls": len(err_t),
            "tuned_banana_fp": t_banana_fp,
            "total_base_err": len(fp_b) + len(fn_b) + len(err_b),
        })

    # 挑選最具代表性的錯誤案例：確保 FP（特別是香蕉多框）、FN、CLS 皆有入選
    selected = []
    seen = set()

    def pick_top(items, limit):
        for item in items:
            if len(selected) >= max_cases or limit <= 0:
                break
            if item["stem"] not in seen:
                seen.add(item["stem"])
                selected.append(item)
                limit -= 1

    pick_top(sorted((c for c in candidates if c["base_banana_fp"] > 0),
                    key=lambda x: (x["base_banana_fp"], x["base_banana_fp"] - x["tuned_banana_fp"]), reverse=True), 4)
    pick_top(sorted((c for c in candidates if c["base_cls"] > 0),
                    key=lambda x: (x["base_cls"], x["total_base_err"]), reverse=True), 2)
    pick_top(sorted((c for c in candidates if c["base_fn"] > 0),
                    key=lambda x: (x["base_fn"], x["total_base_err"]), reverse=True), 2)
    pick_top(sorted(candidates, key=lambda x: x["total_base_err"], reverse=True), max_cases)

    exported_cases = []
    for item in selected:
        left_title = (
            f"調參前 (conf={base_conf:.2f}, IoU={base_iou:.2f})｜"
            f"多框:{item['base_fp']} 漏框:{item['base_fn']} 誤判:{item['base_cls']}"
        )
        right_title = (
            f"調參後 (conf={tuned_conf:.2f}, IoU={tuned_iou:.2f})｜"
            f"多框:{item['tuned_fp']} 漏框:{item['tuned_fn']} 誤判:{item['tuned_cls']}"
        )
        left_panel = _draw_error_panel(item["img"], item["pred_b"], item["truth"], left_title, iou_thresh)
        right_panel = _draw_error_panel(item["img"], item["pred_t"], item["truth"], right_title, iou_thresh)

        divider = np.full((left_panel.shape[0], 6, 3), (255, 255, 255), dtype=np.uint8)
        combined = np.hstack([left_panel, divider, right_panel])

        rel_img = f"results/failure_cases/{item['stem']}_compare.jpg"
        imwrite_unicode(Path(rel_img), combined)

        fp_diff = item["tuned_fp"] - item["base_fp"]
        fn_diff = item["tuned_fn"] - item["base_fn"]
        cls_diff = item["tuned_cls"] - item["base_cls"]
        notes = []
        if fp_diff < 0:
            notes.append(f"多框減少 {-fp_diff} 個")
        elif fp_diff > 0:
            notes.append(f"多框增加 {fp_diff} 個")
        if fn_diff > 0:
            notes.append(f"漏框增加 {fn_diff} 個")
        elif fn_diff < 0:
            notes.append(f"漏框減少 {-fn_diff} 個")
        if cls_diff < 0:
            notes.append(f"類別誤判減少 {-cls_diff} 個")
        if not notes:
            notes.append("調參前後錯誤數相同")

        exported_cases.append({
            "image_id": item["stem"],
            "image_path": rel_img,
            "error_types": item["error_types"],
            "base_fp": item["base_fp"],
            "base_fn": item["base_fn"],
            "base_cls": item["base_cls"],
            "base_banana_fp": item["base_banana_fp"],
            "tuned_fp": item["tuned_fp"],
            "tuned_fn": item["tuned_fn"],
            "tuned_cls": item["tuned_cls"],
            "tuned_banana_fp": item["tuned_banana_fp"],
            "note": "、".join(notes),
        })

    payload = {
        "baseline_params": {"conf": base_conf, "nms_iou": base_iou},
        "tuned_params": {"conf": tuned_conf, "nms_iou": tuned_iou},
        "eval_iou_thresh": iou_thresh,
        "total_failure_images_baseline": len(candidates),
        "totals_baseline": totals_base,
        "totals_tuned": totals_tuned,
        "cases": exported_cases,
    }
    (OUT / "failure_cases.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def resolve_robust_weights() -> Path:
    robust_weights = Path("runs/yolov8s_robust/weights/best.pt")
    if not robust_weights.exists():
        robust_weights = Path("weights/yolov8s_robust.pt")
    return robust_weights


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="產生測試結果圖表、香蕉 NMS 權衡曲線與錯誤案例對比圖")
    ap.add_argument("--conf", type=float, default=0.25, help="混淆矩陣與對照基準的信心分數門檻")
    ap.add_argument("--nms-iou", type=float, default=0.70, help="混淆矩陣與對照基準的 NMS IoU 門檻")
    ap.add_argument("--max-cases", type=int, default=8, help="最多匯出幾張代表性錯誤案例對比圖")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    plot_conditions()

    model = YOLO(resolve_robust_weights())
    cm = plot_confusion_matrix(model, conf=args.conf, nms_iou=args.nms_iou)
    right = int(np.trace(cm[:6, :6]))
    print(f"正確 {right}，類別錯誤 {int(cm[:6, :6].sum() - right)}，多框 {int(cm[:6, 6].sum())}，沒找到 {int(cm[6, :6].sum())}")
    print(f"多框的香蕉 {int(cm[1, 6] + cm[4, 6])}")

    if plot_nms_tradeoff():
        print("已產生香蕉 NMS 權衡圖：results/banana_nms_tradeoff.png")

    fc = export_failure_cases(model, base_conf=args.conf, base_iou=args.nms_iou, max_cases=args.max_cases)
    tb, tt = fc["totals_baseline"], fc["totals_tuned"]
    print(
        f"已匯出 {len(fc['cases'])} 張錯誤案例對比圖至 results/failure_cases/｜"
        f"香蕉多框 {tb['banana_fp']} → {tt['banana_fp']}，整體多框 {tb['fp']} → {tt['fp']}，漏框 {tb['fn']} → {tt['fn']}"
    )
