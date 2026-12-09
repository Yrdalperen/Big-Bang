"""Tespit için kare hazırlama: karede bir kez yapılan dönüşümler.

Adımlar:
  1) Kanal düzeltme: BGRA -> BGR, tek kanal -> BGR
  2) ROI (ilgi bölgesi): karenin sadece levha olabilecek kısmı alınır       [ayar: preprocess.roi]
  3) BGR -> HSV (renk maskeleri) ve BGR -> gri (kenar ve MSER)
  4) CLAHE: HSV'nin V (parlaklık) kanalında bölgesel kontrast eşitleme       [ayar: preprocess.clahe]

ROI ve CLAHE şu an kapalı (enabled: false). Değerleri henüz ölçülmedi. Açılırlarsa maske
eşiklerinin yeniden ölçülmesi gerekir (bkz. image_processing_rationale.md).

Çıktı koordinatları: ROI açıkken maskeler kırpılmış görüntüde çalışır. `offset` (x, y) ile
kutular tekrar tam karenin koordinatlarına taşınır (bkz. shift_boxes).
"""
from functools import lru_cache

import cv2
import numpy as np

from src.image_processing.config import load_config


def to_bgr(img):
    """CARLA ham karesi BGRA olabilir; gri görüntüler de 3 kanala çevrilir."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def roi_bounds(shape, roi_cfg):
    """ROI'nin piksel sınırları (x1, y1, x2, y2). Ayarlar karenin oranı olarak (0-1) verilir."""
    h, w = shape[:2]
    if not roi_cfg.get("enabled", False):
        return 0, 0, w, h
    x1, x2 = int(round(roi_cfg["x_min"] * w)), int(round(roi_cfg["x_max"] * w))
    y1, y2 = int(round(roi_cfg["y_min"] * h)), int(round(roi_cfg["y_max"] * h))
    return x1, y1, x2, y2


@lru_cache(maxsize=8)
def _clahe(clip_limit, tile_grid_size):
    # CLAHE nesnesi bir kez oluşturulur, her karede yeniden kurulmaz
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))


def apply_clahe_v(hsv, clahe_cfg):
    """V kanalına CLAHE uygular; H ve S (renk tonu ve doygunluk) değişmez."""
    h, s, v = cv2.split(hsv)
    v = _clahe(float(clahe_cfg["clip_limit"]), int(clahe_cfg["tile_grid_size"])).apply(v)
    return cv2.merge((h, s, v))


def prepare(img, cfg=None):
    """Kareyi maskeler için hazırlar.
    Dönüş: {"bgr", "hsv", "gray", "offset"} — hepsi ROI'ye kırpılmış; offset = (x1, y1)."""
    cfg = cfg or load_config()
    pre = cfg["preprocess"]
    bgr = to_bgr(img)
    x1, y1, x2, y2 = roi_bounds(bgr.shape, pre["roi"])
    bgr = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if pre["clahe"].get("enabled", False):
        hsv = apply_clahe_v(hsv, pre["clahe"])
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {"bgr": bgr, "hsv": hsv, "gray": gray, "offset": (x1, y1)}


def shift_boxes(boxes, offset):
    """Kırpılmış görüntüdeki kutuları tam karenin koordinatlarına taşır."""
    dx, dy = offset
    if dx == 0 and dy == 0:
        return boxes
    return [[b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy] for b in boxes]
