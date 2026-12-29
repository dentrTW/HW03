"""水果新鮮度偵測系統：網頁介面。

執行：python app.py，再用瀏覽器打開 http://127.0.0.1:7860
"""
from pathlib import Path

import cv2
import gradio as gr
from ultralytics import YOLO

HERE = Path(__file__).parent
MODEL = YOLO(HERE / "weights/yolov8s_robust.pt")
NAMES = {
    "fresh_apple": "新鮮蘋果", "fresh_banana": "新鮮香蕉", "fresh_orange": "新鮮柳橙",
    "rotten_apple": "腐爛蘋果", "rotten_banana": "腐爛香蕉", "rotten_orange": "腐爛柳橙",
}
GREEN, RED = (40, 160, 40), (40, 40, 210)  # OpenCV 的顏色順序是 BGR


def resize(img, size=640):
    """長邊縮放到 640，和訓練時的大小一致。"""
    scale = size / max(img.shape[:2])
    return cv2.resize(img, None, fx=scale, fy=scale)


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


def detect(photo):
    if photo is None:
        raise gr.Error("請先上傳一張照片")
    img = resize(cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))
    result = MODEL.predict(img, conf=0.25, imgsz=640, verbose=False)[0]

    boxes = [(result.names[int(b.cls)], float(b.conf), [int(v) for v in b.xyxy[0]])
             for b in result.boxes]
    fresh = sum(name.startswith("fresh") for name, _, _ in boxes)
    if boxes:
        summary = f"### 找到 {len(boxes)} 個水果：新鮮 {fresh} 個，腐爛 {len(boxes) - fresh} 個"
    else:
        summary = "### 沒有找到水果"
    table = [[NAMES[name], f"{score:.2f}"] for name, score, _ in boxes]
    return cv2.cvtColor(draw(img, boxes), cv2.COLOR_BGR2RGB), summary, table


with gr.Blocks(title="水果新鮮度偵測系統", analytics_enabled=False) as demo:
    gr.Markdown("# 水果新鮮度偵測系統\n上傳蘋果、香蕉或柳橙的照片，系統會框出水果，並判斷新鮮或腐爛。")
    with gr.Row():
        with gr.Column():
            photo = gr.Image(label="照片", type="numpy", sources=["upload", "webcam"], height=360)
            button = gr.Button("開始偵測", variant="primary")
        with gr.Column():
            gr.Markdown("偵測結果（綠框：新鮮，紅框：腐爛）")
            output = gr.Image(show_label=False, height=360)
            summary = gr.Markdown()
            table = gr.Dataframe(headers=["類別", "信心分數"], label="每個水果的結果", interactive=False)
    gr.Examples([str(p) for p in sorted((HERE / "examples").glob("*.jpg"))], inputs=photo, label="範例照片")
    button.click(detect, photo, [output, summary, table])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True)
