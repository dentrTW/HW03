"""用沒參與訓練的測試集評估模型，並測試照片變暗、模糊、有雜訊時的表現。"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from image_ops import add_noise, blur, darken

DATA, TMP, OUT = Path("dataset"), Path("dataset_test_variants"), Path("results")
CONDITIONS = ["clean", "dark", "blur", "noise"]


def make_variants():
    """產生變暗、模糊、有雜訊的測試照片，標註框直接沿用。"""
    rng = np.random.default_rng(0)
    if TMP.exists():
        shutil.rmtree(TMP)
    for f in sorted((DATA / "images/test").glob("*.jpg")):
        img = cv2.imread(str(f))
        versions = {"clean": img, "dark": darken(img, 0.25),
                    "blur": blur(img, 6), "noise": add_noise(img, 50, rng)}
        for name, v in versions.items():
            for kind in ("images", "labels"):
                (TMP / kind / name).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(TMP / "images" / name / f"{f.stem}.png"), v)
            shutil.copy(DATA / "labels/test" / f"{f.stem}.txt", TMP / "labels" / name)
    names = (DATA / "data.yaml").read_text().split("names:")[1]
    for name in CONDITIONS:
        folder = (TMP / "images" / name).resolve().as_posix()
        (TMP / f"{name}.yaml").write_text(f"train: {folder}\nval: {folder}\nnames:{names}")


def evaluate(model_name, condition):
    model = YOLO(f"runs/{model_name}/weights/best.pt")
    m = model.val(data=str(TMP / f"{condition}.yaml"), imgsz=640, batch=8, device=0,
                  workers=0, verbose=False, plots=False,
                  project=str(Path("runs").resolve()),
                  name=f"test_{model_name}_{condition}", exist_ok=True)
    return {"precision": float(m.box.mp), "recall": float(m.box.mr),
            "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_variants()
    results = {
        "yolov5n": {"clean": evaluate("yolov5n", "clean")},
        "yolov8s": {c: evaluate("yolov8s", c) for c in CONDITIONS},
        "yolov8s_robust": {c: evaluate("yolov8s_robust", c) for c in CONDITIONS},
    }
    (OUT / "test_results.json").write_text(json.dumps(results, indent=2))
    for model, tests in results.items():
        for c, r in tests.items():
            print(f"{model:15} {c:6} P={r['precision']:.3f} R={r['recall']:.3f} "
                  f"mAP50={r['mAP50']:.3f} mAP50-95={r['mAP50_95']:.3f}")
