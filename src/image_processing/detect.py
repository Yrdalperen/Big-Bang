"""Trafik levhası aday tespiti: projenin detect() giriş noktası.

Değerlendirme ve hat betikleri bu fonksiyonu `src.image_processing.detect:detect` adıyla çağırır
(src/evaluation/eval_detection.py, src/integration/pipeline.py).

Adımlar:
  1) Kare hazırlama: kanal düzeltme, ROI, BGR -> HSV ve gri        [ayar: preprocess]
  2) Adaylar: kırmızı, mavi, 30 (kenar + MSER + gri maske)          [ayar: color_masks, hiz_30_candidates]
  3) Kutular tam karenin koordinatlarına taşınır (ROI kapalıyken etkisiz)
  4) Filtre: kısa kenarı min_side'dan küçük adaylar atılır          [ayar: filters.min_side]

Kutu biçimi: [x1, y1, x2, y2], piksel, tam sayı; x2 ve y2 kutunun dışındaki ilk piksel.
Bütün sayılar experiments/configs/image_processing.json dosyasından gelir.
"""
from src.image_processing.config import load_config
from src.image_processing.masks import blue_candidates, hiz30_candidates, red_candidates
from src.image_processing.preprocess import prepare, shift_boxes

GROUPS = ("red", "blue", "hiz_30")


def generate_candidates(img_bgr, cfg=None):
    """Filtresiz adaylar, renk grubuna göre ayrı:
    {"red": {"boxes": [...], "areas": [...]}, "blue": {...}, "hiz_30": {...}}.
    Gruplar ayrı tutulur, çünkü filtre eşikleri her grup için ayrı seçilecek.
    areas[i] = i. adayın bölge alanı (piksel); doluluk = alan / kutu alanı."""
    cfg = cfg or load_config()
    p = prepare(img_bgr, cfg)
    groups = {
        "red": red_candidates(p["hsv"], cfg),
        "blue": blue_candidates(p["hsv"], cfg),
        "hiz_30": hiz30_candidates(p["gray"], p["hsv"], cfg),
    }
    return {name: {"boxes": shift_boxes(boxes, p["offset"]), "areas": list(areas)}
            for name, (boxes, areas) in groups.items()}


def filter_min_side(boxes, min_side):
    """Kısa kenarı min_side pikselden küçük kutuları atar."""
    return [b for b in boxes if min(b[2] - b[0], b[3] - b[1]) >= min_side]


def apply_filters(groups, cfg):
    """Filtreleri her gruba uygular ve tek listede birleştirir."""
    f = cfg["filters"]
    out = []
    for name in GROUPS:
        out += filter_min_side(groups[name]["boxes"], f["min_side"])
    return out


def detect(img_bgr, cfg=None):
    """Kareden levha adayları: [[x1, y1, x2, y2], ...]."""
    cfg = cfg or load_config()
    return apply_filters(generate_candidates(img_bgr, cfg), cfg)


def detect_unfiltered(img_bgr, cfg=None):
    """Filtresiz bütün adaylar (sadece ölçüm için: filtrelerin kaç levha kaybettirdiğini görmek)."""
    groups = generate_candidates(img_bgr, cfg)
    return [b for name in GROUPS for b in groups[name]["boxes"]]
