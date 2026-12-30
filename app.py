"""水果新鮮度偵測系統：網頁介面。

執行：python app.py，再用瀏覽器打開 http://127.0.0.1:7860
"""
from pathlib import Path
import time

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

from image_ops import add_noise, blur, darken

HERE = Path(__file__).parent
MODELS = {
    "加強版（訓練時加入變暗、模糊、雜訊）": YOLO(HERE / "weights/yolov8s_robust.pt"),
    "原本的 YOLOv8s": YOLO(HERE / "weights/yolov8s.pt"),
}
NAMES = {
    "fresh_apple": "新鮮蘋果", "fresh_banana": "新鮮香蕉", "fresh_orange": "新鮮柳橙",
    "rotten_apple": "腐爛蘋果", "rotten_banana": "腐爛香蕉", "rotten_orange": "腐爛柳橙",
}
GREEN, RED = (40, 160, 40), (40, 40, 210)  # OpenCV 的顏色順序是 BGR


def resize(img, size=640):
    """長邊縮放到 640，讓模糊和雜訊的強度和測試時一致。"""
    scale = size / max(img.shape[:2])
    return cv2.resize(img, None, fx=scale, fy=scale)


def change_photo(img, condition):
    """模擬拍照條件不好，強度和 evaluate.py 的測試相同。"""
    if condition == "變暗":
        return darken(img, 0.25)
    if condition == "模糊":
        return blur(img, 6)
    if condition == "雜訊":
        return add_noise(img, 50, np.random.default_rng(42))
    return img


def draw(img, boxes):
    """畫框：新鮮用綠色，腐爛用紅色。"""
    out = img.copy()
    for name, conf, (x1, y1, x2, y2) in boxes:
        color = GREEN if name.startswith("fresh") else RED
        text = f"{name} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(y1, h + 10)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        cv2.rectangle(out, (x1, top - h - 10), (x1 + w + 6, top), color, -1)
        cv2.putText(out, text, (x1 + 3, top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def detect(photo, model_name, condition, conf):
    if photo is None:
        return None, "請先上傳圖片或點選下方範例圖片", []
    img = resize(cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))
    img = change_photo(img, condition)

    t0 = time.perf_counter()
    # 加入 iou=0.45 抑制同一根香蕉的重複/局部重疊框
    result = MODELS[model_name].predict(img, conf=conf, iou=0.45, imgsz=640, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    boxes = [(result.names[int(b.cls)], float(b.conf), [int(v) for v in b.xyxy[0]])
             for b in result.boxes]
    fresh = sum(name.startswith("fresh") for name, _, _ in boxes)
    if boxes:
        summary = f"### 找到 {len(boxes)} 個水果：新鮮 {fresh} 個，腐爛 {len(boxes) - fresh} 個（耗時 {elapsed_ms:.1f} ms）"
    else:
        summary = f"### 沒有找到水果，可以把信心分數門檻調低再試一次（耗時 {elapsed_ms:.1f} ms）"
    table = [[NAMES[name], f"{score:.2f}"] for name, score, _ in boxes]
    return cv2.cvtColor(draw(img, boxes), cv2.COLOR_BGR2RGB), summary, table


with gr.Blocks(title="水果新鮮度偵測系統", analytics_enabled=False) as demo:
    gr.Markdown("# 水果新鮮度偵測系統\n上傳蘋果、香蕉或柳橙的照片，系統會自動框出水果，並判斷新鮮或腐爛。")
    with gr.Row():
        with gr.Column():
            photo = gr.Image(label="照片", type="numpy", sources=["upload", "webcam"], height=360)
            model_name = gr.Radio(list(MODELS), value=list(MODELS)[0], label="模型")
            condition = gr.Radio(["原圖", "變暗", "模糊", "雜訊"], value="原圖", label="模擬拍照條件")
            conf = gr.Slider(0.05, 0.95, value=0.45, step=0.05, label="信心分數門檻")
        with gr.Column():
            gr.Markdown("偵測結果（綠框：新鮮，紅框：腐爛）")
            output = gr.Image(show_label=False, height=360)
            summary = gr.Markdown()
            table = gr.Dataframe(headers=["類別", "信心分數"], label="每個水果的結果", interactive=False)
    gr.Examples([str(p) for p in sorted((HERE / "examples").glob("*.jpg"))], inputs=photo, label="範例照片")

    inputs = [photo, model_name, condition, conf]
    outputs = [output, summary, table]

    photo.change(detect, inputs, outputs)
    model_name.change(detect, inputs, outputs)
    condition.change(detect, inputs, outputs)
    conf.release(detect, inputs, outputs)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True)