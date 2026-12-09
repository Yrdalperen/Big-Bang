"""Renk maskeleri ve aday bölgeler.

Kırmızı (Dur, Yol Ver, Kasis): HSV maske -> bağlantılı bileşenlerin kutuları
Mavi (Yaya geçidi):            HSV maske -> parçalar -> yakınlık gruplaması (levha 3 parçaya bölünür)
30 levhası:                    kenar (Canny) + MSER + gri maske adaylarının birleşimi

Bütün değerler experiments/configs/image_processing.json'dan gelir. Seçilme gerekçeleri ve
ölçümler: experiments/configs/image_processing_rationale.md,
experiments/scripts/measure_image_processing.py (aynı hesaplar).

Kutu biçimi her yerde [x1, y1, x2, y2] (etiketlerle ve değerlendirme betiğiyle aynı).
"""
from functools import lru_cache

import cv2
import numpy as np

_SHAPES = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT}


# ---------------------------------------------------------------- ortak

def color_mask(hsv, h_ranges, s_min, v_min):
    """H aralıklarından birine giren, S >= s_min ve V >= v_min olan pikseller 1, diğerleri 0."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    in_h = np.zeros(h.shape, dtype=bool)
    for lo, hi in h_ranges:
        in_h |= (h >= lo) & (h <= hi)
    return (in_h & (s >= s_min) & (v >= v_min)).astype(np.uint8)


def apply_morphology(mask, morph_cfg):
    """Ayar açıksa maskeye açma ya da kapama uygular (şu an kapalı)."""
    if not morph_cfg.get("enabled", False):
        return mask
    n = int(morph_cfg["kernel_size"])
    kernel = cv2.getStructuringElement(_SHAPES[morph_cfg["kernel_shape"]], (n, n))
    op = cv2.MORPH_OPEN if morph_cfg["operation"] == "open" else cv2.MORPH_CLOSE
    return cv2.morphologyEx(mask, op, kernel)


def component_boxes(mask):
    """Maskedeki bağlantılı bileşenlerin (8-komşuluk) sınır kutuları ve alanları."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, _ in stats[1:]], \
           [int(a) for a in stats[1:, 4]]


def group_boxes(boxes, alpha):
    """Yakınlık gruplaması: iki kutu arasındaki yatay ve dikey boşluk, ikisinden büyük
    olanın yüksekliğinin alpha katından küçükse aynı gruba girer (zincirleme).
    Her grubun dış kutusu bir aday olur."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        a = boxes[i]
        for j in range(i + 1, n):
            b = boxes[j]
            h = max(a[3] - a[1], b[3] - b[1])
            dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
            dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
            if dx <= alpha * h and dy <= alpha * h:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(boxes[i])
    return [[min(b[0] for b in g), min(b[1] for b in g), max(b[2] for b in g), max(b[3] for b in g)]
            for g in groups.values()]


# ---------------------------------------------------------------- renkli levhalar

def red_mask(hsv, cfg):
    c = cfg["color_masks"]["red"]
    return apply_morphology(color_mask(hsv, c["h_ranges"], c["s_min"], c["v_min"]), cfg["morphology"])


def blue_mask(hsv, cfg):
    c = cfg["color_masks"]["blue"]
    return apply_morphology(color_mask(hsv, c["h_ranges"], c["s_min"], c["v_min"]), cfg["morphology"])


def red_candidates(hsv, cfg):
    """Kırmızı levha adayları: kırmızı maskedeki her leke bir aday."""
    boxes, _ = component_boxes(red_mask(hsv, cfg))
    return boxes


def blue_candidates(hsv, cfg):
    """Yaya geçidi adayları: mavi parçalar (çok küçükler atılır) yakınlığa göre gruplanır."""
    g = cfg["color_masks"]["blue"]["grouping"]
    boxes, areas = component_boxes(blue_mask(hsv, cfg))
    parts = [b for b, a in zip(boxes, areas) if (b[2] - b[0]) * (b[3] - b[1]) >= g["min_part_area"]]
    return group_boxes(parts, g["alpha"])


# ---------------------------------------------------------------- 30 levhası

def edge_candidates(gray, edge_cfg):
    """Kenar yöntemi: Gauss bulanıklaştırma -> Canny -> kapama -> konturların kutuları."""
    k = int(edge_cfg["blur_kernel"])
    g = cv2.GaussianBlur(gray, (k, k), 0) if k else gray
    e = cv2.Canny(g, edge_cfg["canny_low"], edge_cfg["canny_high"])
    c = int(edge_cfg["close_kernel"])
    if c:
        kernel = cv2.getStructuringElement(_SHAPES[edge_cfg["close_kernel_shape"]], (c, c))
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [[x, y, x + w, y + h] for x, y, w, h in map(cv2.boundingRect, contours)]


@lru_cache(maxsize=8)
def _mser(delta, min_area, max_area):
    # MSER nesnesi bir kez oluşturulur, her karede yeniden kurulmaz
    return cv2.MSER_create(delta=delta, min_area=min_area, max_area=max_area)


def mser_candidates(gray, mser_cfg):
    """MSER: eşik değişse de şeklini koruyan (kararlı) bölgelerin kutuları."""
    m = _mser(int(mser_cfg["delta"]), int(mser_cfg["min_area"]), int(mser_cfg["max_area"]))
    return [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h in m.detectRegions(gray)[1]]


def gray_candidates(hsv, gray_cfg):
    """Gri maske: düşük doygunluklu ve parlak pikseller (levhanın beyaz-gri zemini)."""
    mask = ((hsv[..., 1] <= gray_cfg["s_max"]) & (hsv[..., 2] >= gray_cfg["v_min"])).astype(np.uint8)
    boxes, _ = component_boxes(mask)
    return boxes


def hiz30_candidates(gray, hsv, cfg):
    """30 levhası adayları: ayardaki yöntemlerin (kenar, MSER, gri maske) birleşimi."""
    c = cfg["hiz_30_candidates"]
    out = []
    if "edge" in c["methods"]:
        out += edge_candidates(gray, c["edge"])
    if "mser" in c["methods"]:
        out += mser_candidates(gray, c["mser"])
    if "gray_mask" in c["methods"]:
        out += gray_candidates(hsv, c["gray_mask"])
    return out
