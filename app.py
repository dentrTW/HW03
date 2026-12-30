"""水果新鮮度偵測系統：網頁介面。

執行：python app.py，再用瀏覽器打開 http://127.0.0.1:7860
"""
import csv
import json
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO

from image_ops import add_noise, blur, darken

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
DEVICE_LABEL = f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"

MODEL_SPECS = {
    "加強版 YOLOv8s（抗變暗／模糊／雜訊）": HERE / "weights/yolov8s_robust.pt",
    "一般版 YOLOv8s（僅原圖訓練）": HERE / "weights/yolov8s.pt",
}
ROBUST_KEY = "加強版 YOLOv8s（抗變暗／模糊／雜訊）"
BASE_KEY = "一般版 YOLOv8s（僅原圖訓練）"
ALL_CONDITIONS = ["原圖", "變暗", "模糊", "雜訊"]

_MODEL_CACHE: dict[str, YOLO] = {}

NAMES = {
    "fresh_apple": "新鮮蘋果",
    "fresh_banana": "新鮮香蕉",
    "fresh_orange": "新鮮柳橙",
    "rotten_apple": "腐爛蘋果",
    "rotten_banana": "腐爛香蕉",
    "rotten_orange": "腐爛柳橙",
}
GREEN, RED = (40, 160, 40), (40, 40, 210)  # OpenCV 的顏色順序是 BGR
EXAMPLE_IMAGES = [str(p) for p in sorted((HERE / "examples").glob("*.jpg"))]


def _load_cjk_font(size: int = 18):
    """尋找系統內建中文字型，讓偵測框可直接顯示中文標籤；找不到時回傳 None 退回英文。"""
    candidates = [
        Path("C:/Windows/Fonts/msjhbd.ttc"),
        Path("C:/Windows/Fonts/msjh.ttc"),
        Path("C:/Windows/Fonts/kaiu.ttf"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return None


CJK_FONT = _load_cjk_font(18)


def get_model(model_name: str) -> YOLO:
    """延遲載入並快取 YOLO 模型，加快啟動速度。"""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = YOLO(MODEL_SPECS[model_name])
    return _MODEL_CACHE[model_name]


def resize(img: np.ndarray, size: int = 640) -> np.ndarray:
    """長邊縮放到 640，讓模糊和雜訊的強度和測試時一致。"""
    scale = size / max(img.shape[:2])
    return cv2.resize(img, None, fx=scale, fy=scale)


def to_bgr(photo: np.ndarray) -> np.ndarray:
    """安全轉換輸入影像為 OpenCV BGR 格式。"""
    if photo.ndim == 2:
        return cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
    if photo.shape[2] == 4:
        return cv2.cvtColor(photo, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)


def change_photo(img: np.ndarray, condition: str, intensity: float = 1.0) -> np.ndarray:
    """模擬拍照條件不好；intensity=1.0 時與 evaluate.py 的標準測試強度完全相同。"""
    if condition == "變暗":
        factor = max(0.10, 1.0 - 0.75 * intensity)
        return darken(img, factor)
    if condition == "模糊":
        return blur(img, max(0.5, 6.0 * intensity))
    if condition == "雜訊":
        return add_noise(img, max(1.0, 50.0 * intensity), np.random.default_rng(42))
    return img


def draw(img: np.ndarray, boxes: list[tuple[int, str, float, list[int]]]) -> np.ndarray:
    """畫框：新鮮用綠色，腐爛用紅色，並加上編號與中文標籤。"""
    out = img.copy()
    img_h, img_w = out.shape[:2]

    if CJK_FONT is not None and boxes:
        pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        drawer = ImageDraw.Draw(pil_img)
        for idx, name, conf, (x1, y1, x2, y2) in boxes:
            rgb_color = (40, 160, 40) if name.startswith("fresh") else (210, 40, 40)
            label = f"#{idx} {NAMES.get(name, name)} {conf:.2f}"
            bbox = drawer.textbbox((0, 0), label, font=CJK_FONT)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad_x, pad_y = 6, 4
            box_w, box_h = tw + pad_x * 2, th + pad_y * 2
            top = max(0, y1 - box_h)
            left = max(0, min(x1, img_w - box_w))
            drawer.rectangle([x1, y1, x2, y2], outline=rgb_color, width=3)
            drawer.rectangle([left, top, min(img_w, left + box_w), top + box_h], fill=rgb_color)
            drawer.text((left + pad_x, top + pad_y - bbox[1]), label, font=CJK_FONT, fill=(255, 255, 255))
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    for idx, name, conf, (x1, y1, x2, y2) in boxes:
        color = GREEN if name.startswith("fresh") else RED
        text = f"#{idx} {name} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(y1, h + 10)
        left = max(0, min(x1, img_w - w - 8))
        right = min(img_w, left + w + 6)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        cv2.rectangle(out, (left, top - h - 10), (right, top), color, -1)
        cv2.putText(out, text, (left + 3, top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return out


def freshness_advice(total: int, fresh: int) -> str:
    """根據新鮮與腐爛數量給出品管分級建議。"""
    if total == 0:
        return "提示：未偵測到水果，可試著調低「信心分數門檻」或調整拍攝角度。"
    if fresh == total:
        return "品管判定：**全數新鮮**，品質良好，可正常保存或販售。"
    if fresh == 0:
        return "品管判定：**全數腐爛**，建議淘汰處理，不建議食用或販售。"
    return "品管判定：**混合狀態（含腐爛果實）**，建議立即挑除紅框腐爛水果，避免影響周圍新鮮果實。"


def run_inference(img_bgr: np.ndarray, model_name: str, conf: float, iou: float):
    """對已前處理的 BGR 影像執行推論，回傳 (標註後RGB圖, boxes, 耗時ms)。"""
    t0 = time.perf_counter()
    result = get_model(model_name).predict(img_bgr, conf=conf, iou=iou, imgsz=640, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    raw_boxes = [
        (result.names[int(b.cls)], float(b.conf), [int(v) for v in b.xyxy[0]])
        for b in result.boxes
    ]
    raw_boxes.sort(key=lambda item: item[1], reverse=True)
    boxes = [(i + 1, name, score, coords) for i, (name, score, coords) in enumerate(raw_boxes)]

    annotated_rgb = cv2.cvtColor(draw(img_bgr, boxes), cv2.COLOR_BGR2RGB)
    return annotated_rgb, boxes, elapsed_ms


def format_result(boxes: list[tuple[int, str, float, list[int]]], elapsed_ms: float):
    """將偵測框整理成摘要文字與表格資料。"""
    total = len(boxes)
    fresh = sum(name.startswith("fresh") for _, name, _, _ in boxes)
    rotten = total - fresh
    advice = freshness_advice(total, fresh)
    if total:
        fresh_rate = fresh / total * 100
        summary = (
            f"### 找到 {total} 個水果：新鮮 {fresh} 個、腐爛 {rotten} 個"
            f"（新鮮率 {fresh_rate:.0f}%｜耗時 {elapsed_ms:.1f} ms）\n\n{advice}"
        )
    else:
        summary = f"### 沒有找到水果（耗時 {elapsed_ms:.1f} ms）\n\n{advice}"

    table = [
        [f"#{idx}", NAMES.get(name, name), "新鮮" if name.startswith("fresh") else "腐爛", f"{score:.2f}"]
        for idx, name, score, _ in boxes
    ]
    return summary, table


def detect(photo, model_name, condition, conf, iou, intensity):
    if photo is None:
        return None, "請先上傳圖片或點選下方範例圖片", []
    img = change_photo(resize(to_bgr(photo)), condition, intensity)
    annotated_rgb, boxes, elapsed_ms = run_inference(img, model_name, conf, iou)
    summary, table = format_result(boxes, elapsed_ms)
    return annotated_rgb, summary, table


def compare_models(photo, condition, conf, iou, intensity):
    """並排比較「加強版」與「一般版」在同一張圖、相同退化條件下的結果。"""
    if photo is None:
        empty_msg = "請先上傳圖片或點選下方範例圖片"
        return None, empty_msg, [], None, empty_msg, [], ""

    img = change_photo(resize(to_bgr(photo)), condition, intensity)
    robust_img, robust_boxes, robust_ms = run_inference(img, ROBUST_KEY, conf, iou)
    base_img, base_boxes, base_ms = run_inference(img, BASE_KEY, conf, iou)

    robust_summary, robust_table = format_result(robust_boxes, robust_ms)
    base_summary, base_table = format_result(base_boxes, base_ms)

    robust_classes = [NAMES.get(name, name) for _, name, _, _ in robust_boxes]
    base_classes = [NAMES.get(name, name) for _, name, _, _ in base_boxes]
    diff_note = (
        f"**比較條件**：`{condition}`（強度 {intensity:.2f}x｜信心門檻 {conf:.2f}｜IoU {iou:.2f}）\n\n"
        f"- **加強版**：偵測到 {len(robust_boxes)} 個（{', '.join(robust_classes) if robust_classes else '無'}）\n"
        f"- **一般版**：偵測到 {len(base_boxes)} 個（{', '.join(base_classes) if base_classes else '無'}）"
    )
    return robust_img, robust_summary, robust_table, base_img, base_summary, base_table, diff_note


def stress_test_all_conditions(photo, conf, iou, intensity):
    """一鍵對同一張圖執行「原圖／變暗／模糊／雜訊」四種條件壓力測試，對比加強版與一般版。"""
    if photo is None:
        return [], [], [], "請先上傳圖片或點選範例圖片，再執行四條件壓力測試。"

    base_bgr = resize(to_bgr(photo))
    robust_gallery = []
    base_gallery = []
    rows = []

    for cond in ALL_CONDITIONS:
        img = change_photo(base_bgr, cond, intensity)
        r_img, r_boxes, r_ms = run_inference(img, ROBUST_KEY, conf, iou)
        b_img, b_boxes, b_ms = run_inference(img, BASE_KEY, conf, iou)

        r_labels = [f"{NAMES.get(n, n)}({s:.2f})" for _, n, s, _ in r_boxes]
        b_labels = [f"{NAMES.get(n, n)}({s:.2f})" for _, n, s, _ in b_boxes]
        r_names = sorted(NAMES.get(n, n) for _, n, _, _ in r_boxes)
        b_names = sorted(NAMES.get(n, n) for _, n, _, _ in b_boxes)

        robust_gallery.append((r_img, f"加強版｜{cond}（{len(r_boxes)} 個）"))
        base_gallery.append((b_img, f"一般版｜{cond}（{len(b_boxes)} 個）"))
        rows.append([
            cond,
            "、".join(r_labels) if r_labels else "未偵測到",
            "、".join(b_labels) if b_labels else "未偵測到",
            "一致" if r_names == b_names else "結果不同",
            f"{r_ms:.0f} / {b_ms:.0f} ms",
        ])

    diff_count = sum(1 for row in rows if row[3] == "結果不同")
    status = (
        f"### 四條件壓力測試完成（強度 {intensity:.2f}x｜信心門檻 {conf:.2f}）\n"
        f"在 4 種拍照條件中，兩模型有 **{diff_count} 種條件**的判定結果不同。"
    )
    return robust_gallery, base_gallery, rows, status


def batch_detect(files, model_name, condition, conf, iou, intensity):
    """批次處理多張照片，回傳品管統計、結果圖庫、明細表格與 CSV 報表。"""
    if not files:
        return "請先上傳至少一張照片。", [], [], None

    gallery_items = []
    rows = []
    total_fruits = 0
    total_fresh = 0
    total_ms = 0.0

    for file_item in files:
        file_path = Path(file_item if isinstance(file_item, str) else file_item.name)
        raw = cv2.imread(str(file_path))
        if raw is None:
            continue
        img = change_photo(resize(raw), condition, intensity)
        annotated_rgb, boxes, elapsed_ms = run_inference(img, model_name, conf, iou)
        total_ms += elapsed_ms

        fresh = sum(name.startswith("fresh") for _, name, _, _ in boxes)
        rotten = len(boxes) - fresh
        total_fruits += len(boxes)
        total_fresh += fresh

        caption = f"{file_path.name}（新鮮 {fresh} / 腐爛 {rotten}）"
        gallery_items.append((annotated_rgb, caption))

        if boxes:
            for idx, name, score, _ in boxes:
                rows.append([
                    file_path.name,
                    f"#{idx}",
                    NAMES.get(name, name),
                    "新鮮" if name.startswith("fresh") else "腐爛",
                    f"{score:.2f}",
                    f"{elapsed_ms:.1f}",
                ])
        else:
            rows.append([file_path.name, "-", "未偵測到水果", "-", "-", f"{elapsed_ms:.1f}"])

    processed = len(gallery_items)
    if processed == 0:
        return "無法讀取上傳的圖片檔案，請確認格式為 JPG/PNG。", [], [], None

    total_rotten = total_fruits - total_fresh
    fresh_rate = (total_fresh / total_fruits * 100) if total_fruits else 0.0
    avg_ms = total_ms / processed
    advice = freshness_advice(total_fruits, total_fresh)
    summary = (
        f"### 批次檢測完成：共 {processed} 張圖片、{total_fruits} 個水果\n"
        f"- **新鮮**：{total_fresh} 個（{fresh_rate:.1f}%）｜**腐爛**：{total_rotten} 個（{100 - fresh_rate if total_fruits else 0:.1f}%）\n"
        f"- **平均每張推論耗時**：{avg_ms:.1f} ms（使用模型：{model_name}）\n"
        f"- {advice}"
    )

    csv_file = Path(tempfile.gettempdir()) / f"fruit_freshness_report_{int(time.time())}.csv"
    with csv_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["檔案名稱", "編號", "類別", "狀態", "信心分數", "單張耗時(ms)"])
        writer.writerows(rows)

    return summary, gallery_items, rows, str(csv_file)


def load_benchmark_rows() -> list[list[str]]:
    """讀取 results/test_results.json 整理成表格顯示在說明分頁。"""
    path = HERE / "results/test_results.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    cond_names = {"clean": "原圖", "dark": "變暗", "blur": "模糊", "noise": "雜訊"}
    model_labels = {
        "yolov5n": "YOLOv5n（對照組）",
        "yolov8s": "一般版 YOLOv8s",
        "yolov8s_robust": "加強版 YOLOv8s",
    }
    rows = []
    for m_key, conds in data.items():
        for c_key, metrics in conds.items():
            rows.append([
                model_labels.get(m_key, m_key),
                cond_names.get(c_key, c_key),
                f"{metrics['precision']:.3f}",
                f"{metrics['recall']:.3f}",
                f"{metrics['mAP50']:.3f}",
                f"{metrics['mAP50_95']:.3f}",
            ])
    return rows


def build_training_curves_figure():
    """從 results/training_log_*.csv 繪製三個模型的驗證集訓練曲線。"""
    logs = [
        ("YOLOv5n（對照組）", HERE / "results/training_log_yolov5n.csv", "#94A3B8", "--"),
        ("一般版 YOLOv8s", HERE / "results/training_log_yolov8s.csv", "#3B82F6", "-"),
        ("加強版 YOLOv8s", HERE / "results/training_log_yolov8s_robust.csv", "#10B981", "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    has_data = False
    for label, path, color, style in logs:
        if not path.exists():
            continue
        epochs, map50, map5095 = [], [], []
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epochs.append(int(row["epoch"]))
                map50.append(float(row["metrics/mAP50(B)"]))
                map5095.append(float(row["metrics/mAP50-95(B)"]))
        if epochs:
            has_data = True
            axes[0].plot(epochs, map50, linestyle=style, linewidth=2, color=color, label=label)
            axes[1].plot(epochs, map5095, linestyle=style, linewidth=2, color=color, label=label)

    if not has_data:
        plt.close(fig)
        return None

    for ax, title in zip(axes, ("驗證集 mAP50 訓練曲線", "驗證集 mAP50-95 訓練曲線")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("分數")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
    axes[0].set_ylim(0.5, 1.02)
    axes[1].set_ylim(0.3, 0.85)
    fig.tight_layout()
    return fig


def build_dataset_distribution_figure():
    """從 results/dataset_report.json 繪製六類水果標註框分布圖。"""
    path = HERE / "results/dataset_report.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    final_boxes = report.get("final_boxes", {})
    if not final_boxes:
        return None

    keys = list(NAMES.keys())
    labels = [NAMES[k] for k in keys]
    x = np.arange(len(keys))
    width = 0.26

    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    for offset, split, title, color in (
        (-width, "train", "訓練集 (1,551 張)", "#1B8A7A"),
        (0.0, "valid", "驗證集 (181 張)", "#3B82F6"),
        (width, "test", "測試集 (107 張)", "#F59E0B"),
    ):
        counts = [final_boxes.get(split, {}).get(k, 0) for k in keys]
        bars = ax.bar(x + offset, counts, width, label=title, color=color)
        ax.bar_label(bars, fontsize=8, padding=2)

    ax.set_xticks(x, labels)
    ax.set_ylabel("標註框數量")
    ax.set_title("資料集清理後各類別標註框數量分布")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


MODEL_DIFF_MD = """
### 加強版 vs 一般版差在哪裡？

兩個模型都使用**完全相同的網路架構（YOLOv8s）與訓練參數**（COCO 預訓練權重、訓練 30 輪、圖片大小 640），唯一差別在於**訓練資料有沒有加入惡劣拍照條件（資料增強）**：

| 項目 | 一般版 YOLOv8s（`yolov8s.pt`） | 加強版 YOLOv8s（`yolov8s_robust.pt`） |
|---|---|---|
| **訓練資料** | 僅使用乾淨的原始水果照片（1,551 張） | 訓練時對變化版照片隨機加上**變暗（0.2–0.6x）**、**高斯模糊（σ 2–7）**、**高斯雜訊（σ 20–60）** |
| **原圖表現（mAP50）** | **0.917**（略高 0.008） | **0.909**（幾乎持平） |
| **變暗表現（mAP50）** | 0.893 | **0.901** |
| **模糊表現（mAP50）** | 0.811（明顯下降） | **0.917**（維持高水準） |
| **雜訊表現（mAP50）** | **0.054**（幾乎失效，Recall 僅 18.4%） | **0.906**（穩定辨識） |
| **適合情境** | 光線充足、畫面非常清晰的理想拍攝環境 | 真實現場／手機隨手拍、暗光、手震失焦或高 ISO 雜訊環境（**系統預設**） |
"""


with gr.Blocks(title="水果新鮮度偵測系統", analytics_enabled=False) as demo:
    gr.Markdown(
        f"# 水果新鮮度偵測系統\n"
        f"上傳蘋果、香蕉或柳橙的照片，系統會自動框出水果並判斷新鮮或腐爛。目前推論裝置：**{DEVICE_LABEL}**"
    )

    with gr.Tabs():
        # ---------- 分頁 1：單張即時偵測 ----------
        with gr.Tab("單張偵測"):
            with gr.Row():
                with gr.Column():
                    photo = gr.Image(label="照片", type="numpy", sources=["upload", "webcam"], height=360)
                    model_name = gr.Radio(list(MODEL_SPECS), value=ROBUST_KEY, label="選擇模型")
                    condition = gr.Radio(ALL_CONDITIONS, value="原圖", label="模擬拍照條件")
                    conf = gr.Slider(0.05, 0.95, value=0.45, step=0.05, label="信心分數門檻（越高越嚴格）")
                    with gr.Accordion("進階參數（IoU 與退化強度）", open=False):
                        iou = gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="NMS IoU 門檻（調低可減少香蕉重疊重複框）")
                        intensity = gr.Slider(0.50, 1.50, value=1.00, step=0.25, label="退化強度倍率（1.0 = 標準測試強度）")
                with gr.Column():
                    gr.Markdown("偵測結果（**綠框**：新鮮，**紅框**：腐爛，框上 `#編號` 與中文標籤對應下表）")
                    output = gr.Image(show_label=False, height=360)
                    summary = gr.Markdown("請先上傳圖片或點選下方範例圖片")
                    table = gr.Dataframe(
                        headers=["編號", "類別", "狀態", "信心分數"],
                        label="每個水果的結果（依信心分數由高到低）",
                        interactive=False,
                    )
            if EXAMPLE_IMAGES:
                gr.Examples(EXAMPLE_IMAGES, inputs=photo, label="範例照片")

            single_inputs = [photo, model_name, condition, conf, iou, intensity]
            single_outputs = [output, summary, table]
            photo.change(detect, single_inputs, single_outputs)
            model_name.change(detect, single_inputs, single_outputs)
            condition.change(detect, single_inputs, single_outputs)
            conf.release(detect, single_inputs, single_outputs)
            iou.release(detect, single_inputs, single_outputs)
            intensity.release(detect, single_inputs, single_outputs)

        # ---------- 分頁 2：模型並排比較 & 四條件壓力測試 ----------
        with gr.Tab("模型並排比較（加強版 vs 一般版）"):
            gr.Markdown(
                "同一張照片同時交給 **加強版** 與 **一般版** 偵測，直接對比差異。"
                "建議點選範例中的**爛蘋果**並切換到 **「雜訊」**，或直接按下方「四條件一鍵壓力測試」！ "
            )
            with gr.Row():
                with gr.Column(scale=1):
                    cmp_photo = gr.Image(label="測試照片", type="numpy", sources=["upload", "webcam"], height=280)
                with gr.Column(scale=1):
                    cmp_condition = gr.Radio(ALL_CONDITIONS, value="雜訊", label="單一模擬拍照條件")
                    cmp_conf = gr.Slider(0.05, 0.95, value=0.45, step=0.05, label="信心分數門檻")
                    cmp_iou = gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="NMS IoU 門檻")
                    cmp_intensity = gr.Slider(0.50, 1.50, value=1.00, step=0.25, label="退化強度倍率（1.0 = 標準測試強度）")
                    cmp_diff = gr.Markdown()

            if EXAMPLE_IMAGES:
                gr.Examples(EXAMPLE_IMAGES, inputs=cmp_photo, label="範例照片（點選即自動並排比較）")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 加強版 YOLOv8s（抗變暗／模糊／雜訊）")
                    cmp_robust_img = gr.Image(show_label=False, height=340)
                    cmp_robust_summary = gr.Markdown()
                    cmp_robust_table = gr.Dataframe(
                        headers=["編號", "類別", "狀態", "信心分數"],
                        interactive=False,
                    )
                with gr.Column():
                    gr.Markdown("### 一般版 YOLOv8s（僅原圖訓練）")
                    cmp_base_img = gr.Image(show_label=False, height=340)
                    cmp_base_summary = gr.Markdown()
                    cmp_base_table = gr.Dataframe(
                        headers=["編號", "類別", "狀態", "信心分數"],
                        interactive=False,
                    )

            gr.Markdown("---\n### 四條件一鍵壓力測試（原圖 ＋ 變暗 ＋ 模糊 ＋ 雜訊）")
            stress_btn = gr.Button("執行四條件一鍵壓力測試", variant="primary")
            stress_status = gr.Markdown()
            stress_table = gr.Dataframe(
                headers=["條件", "加強版偵測結果", "一般版偵測結果", "一致與否", "耗時（加強/一般）"],
                interactive=False,
            )
            with gr.Row():
                stress_robust_gallery = gr.Gallery(label="加強版：四種條件結果", columns=2, height=360)
                stress_base_gallery = gr.Gallery(label="一般版：四種條件結果", columns=2, height=360)

            cmp_inputs = [cmp_photo, cmp_condition, cmp_conf, cmp_iou, cmp_intensity]
            cmp_outputs = [
                cmp_robust_img, cmp_robust_summary, cmp_robust_table,
                cmp_base_img, cmp_base_summary, cmp_base_table,
                cmp_diff,
            ]
            cmp_photo.change(compare_models, cmp_inputs, cmp_outputs)
            cmp_condition.change(compare_models, cmp_inputs, cmp_outputs)
            cmp_conf.release(compare_models, cmp_inputs, cmp_outputs)
            cmp_iou.release(compare_models, cmp_inputs, cmp_outputs)
            cmp_intensity.release(compare_models, cmp_inputs, cmp_outputs)

            stress_btn.click(
                stress_test_all_conditions,
                inputs=[cmp_photo, cmp_conf, cmp_iou, cmp_intensity],
                outputs=[stress_robust_gallery, stress_base_gallery, stress_table, stress_status],
            )

        # ---------- 分頁 3：批次檢測與報表 ----------
        with gr.Tab("批次檢測與報表"):
            gr.Markdown("一次上傳多張水果照片，統計整體新鮮率／腐爛率，並匯出 CSV 品管報表。")
            with gr.Row():
                with gr.Column(scale=1):
                    batch_files = gr.File(label="上傳多張圖片（JPG / PNG）", file_count="multiple", file_types=["image"])
                    batch_model = gr.Radio(list(MODEL_SPECS), value=ROBUST_KEY, label="選擇模型")
                    batch_condition = gr.Radio(ALL_CONDITIONS, value="原圖", label="模擬拍照條件")
                    batch_conf = gr.Slider(0.05, 0.95, value=0.45, step=0.05, label="信心分數門檻")
                    batch_iou = gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="NMS IoU 門檻")
                    batch_intensity = gr.Slider(0.50, 1.50, value=1.00, step=0.25, label="退化強度倍率")
                    batch_btn = gr.Button("開始批次檢測", variant="primary")
                with gr.Column(scale=2):
                    batch_summary = gr.Markdown("上傳圖片後點擊「開始批次檢測」。")
                    batch_gallery = gr.Gallery(label="檢測結果總覽", columns=3, height=340)
                    batch_csv = gr.File(label="下載 CSV 報表")
            batch_table = gr.Dataframe(
                headers=["檔案名稱", "編號", "類別", "狀態", "信心分數", "單張耗時(ms)"],
                label="逐張明細",
                interactive=False,
            )
            batch_btn.click(
                batch_detect,
                inputs=[batch_files, batch_model, batch_condition, batch_conf, batch_iou, batch_intensity],
                outputs=[batch_summary, batch_gallery, batch_table, batch_csv],
            )

        # ---------- 分頁 4：模型差異與實驗結果 ----------
        with gr.Tab("加強版 vs 一般版與實驗數據"):
            gr.Markdown(MODEL_DIFF_MD)
            gr.Markdown("### 測試集完整評估數據（107 張未參與訓練之照片）")
            gr.Dataframe(
                value=load_benchmark_rows(),
                headers=["模型", "照片條件", "Precision", "Recall", "mAP50", "mAP50-95"],
                interactive=False,
            )
            with gr.Row():
                cond_plot = HERE / "results/conditions.png"
                cm_plot = HERE / "results/confusion_matrix.png"
                if cond_plot.exists():
                    gr.Image(value=str(cond_plot), label="不同照片條件的 mAP50 比較", interactive=False)
                if cm_plot.exists():
                    gr.Image(value=str(cm_plot), label="加強版模型混淆矩陣（原圖測試集）", interactive=False)

            training_fig = build_training_curves_figure()
            if training_fig is not None:
                gr.Markdown("### 30 輪訓練收斂曲線（YOLOv5n vs 一般版 YOLOv8s vs 加強版 YOLOv8s）")
                gr.Plot(value=training_fig, label="訓練曲線")

            dataset_fig = build_dataset_distribution_figure()
            if dataset_fig is not None:
                gr.Markdown("### 資料集類別分布（移除漏標與重複影像後）")
                gr.Plot(value=dataset_fig, label="資料集分布")


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True)
