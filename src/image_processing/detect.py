"""Trafik levhası aday tespiti: projenin detect() giriş noktası.

Değerlendirme ve hat betikleri bu fonksiyonu `src.image_processing.detect:detect` adıyla çağırır
(src/evaluation/eval_detection.py, src/integration/pipeline.py).

Adımlar:
  1) Kare hazırlama: kanal düzeltme, ROI, BGR -> HSV ve gri        [ayar: preprocess]
  2) Adaylar: kırmızı, mavi, 30 (kenar + MSER + gri maske)          [ayar: color_masks, hiz_30_candidates]
  3) Kutular tam karenin koordinatlarına taşınır (ROI kapalıyken etkisiz)
  4) Filtreler, her renk grubu için ayrı eşikle                     [ayar: filters]
     a) min_side:   kısa kenarı bu değerden küçük adaylar atılır
     b) max_long:   uzun kenarı bu değerden büyük adaylar atılır (gökyüzü, yarım kare)
     c) aspect:     en-boy (genişlik / yükseklik) aralığın dışındakiler atılır; kare kenarına
                    (border_tol piksel içinde) değen adaylar muaf, çünkü kenarda kesilen levha ince görünür
     d) min_extent: doluluğu (bölge alanı / kutu alanı) bu değerden düşük adaylar atılır; null = uygulanmaz
     e) dedupe_iou: aynı grupta kendinden ÖNCE gelen bir kutuyla IoU >= eşik veren kutu atılır (tekrar)

Kutu biçimi: [x1, y1, x2, y2], piksel, tam sayı; x2 ve y2 kutunun dışındaki ilk piksel.
Bütün sayılar experiments/configs/image_processing.json dosyasından gelir. Eşiklerin nasıl
seçildiği: experiments/configs/image_processing_rationale.md ("Aday filtreleri"),
experiments/scripts/measure_filters.py (aynı fonksiyonları kullanır).
"""
import numpy as np

from src.image_processing.config import load_config
from src.image_processing.masks import blue_candidates, hiz30_candidates, red_candidates
from src.image_processing.preprocess import prepare, shift_boxes

GROUPS = ("red", "blue", "hiz_30")


def generate_candidates(img_bgr, cfg=None):
    """Filtresiz adaylar, renk grubuna göre ayrı:
    {"red": {"boxes": [...], "areas": [...]}, "blue": {...}, "hiz_30": {...}}.
    Gruplar ayrı tutulur, çünkü filtre eşikleri her grup için ayrı.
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


# ---------------------------------------------------------------- filtreler
# Ölçüm betiği (experiments/scripts/measure_filters.py) de bu fonksiyonları kullanır:
# ölçülen şey, canlıda çalışan kodun kendisidir.

def filter_min_side(boxes, min_side):
    """Kısa kenarı min_side pikselden küçük kutuları atar (liste sürümü)."""
    return [b for b in boxes if min(b[2] - b[0], b[3] - b[1]) >= min_side]


def box_props(boxes, areas):
    """Kutu ölçüleri: kısa ve uzun kenar, en-boy (w / h), doluluk (alan / kutu alanı)."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    a = np.asarray(areas, np.float64).reshape(-1)
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    return {"short": np.minimum(w, h), "long": np.maximum(w, h), "aspect": w / h, "extent": a / (w * h)}


def touches_border(boxes, img_w, img_h, tol):
    """Kutunun bir kenarı karenin sınırında mı (tol piksel içinde)?"""
    b = np.asarray(boxes).reshape(-1, 4)
    return (b[:, 0] <= tol) | (b[:, 1] <= tol) | (b[:, 2] >= img_w - tol) | (b[:, 3] >= img_h - tol)


def shape_mask(name, boxes, areas, f, img_w, img_h):
    """Boyut, en-boy ve doluluk filtreleri (a-d). Dönüş: kalan adaylar için True."""
    p = box_props(boxes, areas)
    keep = p["short"] >= f["min_side"]
    keep &= p["long"] <= f["max_long"][name]
    lo, hi = f["aspect"][name]
    in_range = (p["aspect"] >= lo) & (p["aspect"] <= hi)
    keep &= in_range | touches_border(boxes, img_w, img_h, f["border_tol"])
    ext = f["min_extent"][name]
    if ext is not None:
        keep &= p["extent"] >= ext
    return keep


def iou_matrix(a, b):
    """a: (G, 4), b: (N, 4) kutular -> (G, N) IoU matrisi (float32)."""
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa[:, None] + bb[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0).astype(np.float32)


def dedupe_mask(boxes, thr):
    """Tekrarları birleştirme (e): bir kutu, kendinden ÖNCE gelen bir kutuyla IoU >= thr
    veriyorsa atılır. Sırası belli, basit bir kural: sonuç her seferinde aynı."""
    n = len(boxes)
    if n < 2:
        return np.ones(n, bool)
    m = np.triu(iou_matrix(boxes, boxes), k=1)          # sadece i < j çiftleri
    return ~(m >= thr).any(axis=0)


def apply_filters(groups, cfg, img_shape):
    """Filtreleri (a-e) her gruba uygular ve kalanları tek listede birleştirir."""
    f = cfg["filters"]
    img_h, img_w = img_shape[:2]
    out = []
    for name in GROUPS:
        boxes = groups[name]["boxes"]
        if not boxes:
            continue
        b = np.asarray(boxes, np.int64).reshape(-1, 4)
        kept = b[shape_mask(name, b, groups[name]["areas"], f, img_w, img_h)]
        kept = kept[dedupe_mask(kept, f["dedupe_iou"])]
        out += kept.tolist()
    return out


def detect(img_bgr, cfg=None):
    """Kareden levha adayları: [[x1, y1, x2, y2], ...]."""
    cfg = cfg or load_config()
    return apply_filters(generate_candidates(img_bgr, cfg), cfg, img_bgr.shape)


def detect_unfiltered(img_bgr, cfg=None):
    """Filtresiz bütün adaylar (sadece ölçüm için: filtrelerin kaç levha kaybettirdiğini görmek)."""
    groups = generate_candidates(img_bgr, cfg)
    return [b for name in GROUPS for b in groups[name]["boxes"]]
