"""共用的影像處理函式：模擬變暗、模糊、雜訊與跨平台中文路徑讀寫。"""
from pathlib import Path

import cv2
import numpy as np


# ---------- 跨平台中文路徑讀寫 ----------
def imread_unicode(path: str | Path) -> np.ndarray | None:
    """安全讀取影像，支援 Windows 含中文字元之路徑。"""
    file_path = Path(path)
    if not file_path.exists():
        return None
    data = np.fromfile(str(file_path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, img: np.ndarray, params: list[int] | None = None) -> bool:
    """安全寫入影像，支援 Windows 含中文字元之路徑。"""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    ext = file_path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        return False
    buf.tofile(str(file_path))
    return True


# ---------- 影像退化：模擬拍照條件不好 ----------
def darken(img, factor):
    """變暗：每個像素乘上小於 1 的數。"""
    return np.clip(img * factor, 0, 255).astype(np.uint8)


def blur(img, sigma):
    """失焦：高斯模糊，sigma 越大越模糊。"""
    return cv2.GaussianBlur(img, (0, 0), sigma)


def add_noise(img, sigma, rng):
    """雜訊：每個像素加上平均為 0 的高斯隨機數。"""
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)
