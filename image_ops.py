"""共用的影像處理函式：模擬變暗、模糊和雜訊。"""
import cv2
import numpy as np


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
