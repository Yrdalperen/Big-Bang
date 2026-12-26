"""Renk maskeleri ve aday bölgeler.

Kırmızı (Dur, Yol Ver, Kasis): HSV maske -> bağlantılı bileşenlerin kutuları
Mavi (Yaya geçidi):            HSV maske -> parçalar -> yakınlık gruplaması (levha 3 parçaya bölünür)
30 levhası:                    kenar (Canny) + MSER + gri maske adaylarının birleşimi

Bütün değerler experiments/configs/image_processing.json'dan gelir. Seçilme gerekçeleri ve
ölçümler: experiments/configs/image_processing_rationale.md,
experiments/scripts/measure_image_processing.py (aynı hesaplar).

Kutu biçimi her yerde [x1, y1, x2, y2] (etiketlerle ve değerlendirme betiğiyle aynı).
Aday fonksiyonları (boxes, areas) döndürür: areas[i] = i. adayın bölge alanı (piksel), yani kutunun
içinde gerçekten adaya ait olan kısım. Doluluk filtresi için: doluluk = alan / kutu alanı.
"""
import threading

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


def group_boxes(boxes, alpha, areas=None):
    """Yakınlık gruplaması: iki kutu arasındaki yatay ve dikey boşluk, ikisinden büyük
    olanın yüksekliğinin alpha katından küçükse aynı gruba girer (zincirleme).
    Her grubun dış kutusu bir aday olur; grubun alanı parçaların alanlarının toplamıdır.
    Dönüş: (kutular, alanlar)."""
    areas = areas if areas is not None else [0] * len(boxes)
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
        groups.setdefault(find(i), []).append(i)
    out_boxes = [[min(boxes[i][0] for i in g), min(boxes[i][1] for i in g),
                  max(boxes[i][2] for i in g), max(boxes[i][3] for i in g)] for g in groups.values()]
    out_areas = [sum(areas[i] for i in g) for g in groups.values()]
    return out_boxes, out_areas


# ---------------------------------------------------------------- renkli levhalar

def red_mask(hsv, cfg):
    c = cfg["color_masks"]["red"]
    return apply_morphology(color_mask(hsv, c["h_ranges"], c["s_min"], c["v_min"]), cfg["morphology"])


def blue_mask(hsv, cfg):
    c = cfg["color_masks"]["blue"]
    return apply_morphology(color_mask(hsv, c["h_ranges"], c["s_min"], c["v_min"]), cfg["morphology"])


def red_candidates(hsv, cfg):
    """Kırmızı levha adayları: kırmızı maskedeki her leke bir aday. Alan = lekenin piksel sayısı."""
    return component_boxes(red_mask(hsv, cfg))


def blue_candidates(hsv, cfg):
    """Yaya geçidi adayları: mavi parçalar (çok küçükler atılır) yakınlığa göre gruplanır.
    Alan = gruptaki parçaların piksel sayılarının toplamı."""
    g = cfg["color_masks"]["blue"]["grouping"]
    boxes, areas = component_boxes(blue_mask(hsv, cfg))
    keep = [i for i, b in enumerate(boxes) if (b[2] - b[0]) * (b[3] - b[1]) >= g["min_part_area"]]
    return group_boxes([boxes[i] for i in keep], g["alpha"], [areas[i] for i in keep])


# ---------------------------------------------------------------- 30 levhası

def edge_candidates(gray, edge_cfg):
    """Kenar yöntemi: Gauss bulanıklaştırma -> Canny -> kapama -> konturların kutuları.
    Alan = konturun çevrelediği alan (cv2.contourArea)."""
    k = int(edge_cfg["blur_kernel"])
    g = cv2.GaussianBlur(gray, (k, k), 0) if k else gray
    e = cv2.Canny(g, edge_cfg["canny_low"], edge_cfg["canny_high"])
    c = int(edge_cfg["close_kernel"])
    if c:
        kernel = cv2.getStructuringElement(_SHAPES[edge_cfg["close_kernel_shape"]], (c, c))
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [[x, y, x + w, y + h] for x, y, w, h in map(cv2.boundingRect, contours)]
    return boxes, [float(cv2.contourArea(c)) for c in contours]


_local = threading.local()


def _mser(delta, min_area, max_area):
    """MSER nesnesi her iş parçacığında, ayar başına bir kez oluşturulur (her karede yeniden kurulmaz).
    Her iş parçacığının kendi nesnesi var: OpenCV aynı nesnenin aynı anda iki yerden kullanılmasını
    garanti etmez (ör. detect() iki iş parçacığından aynı anda çağrılırsa)."""
    cache = getattr(_local, "mser", None)
    if cache is None:
        cache = _local.mser = {}
    key = (delta, min_area, max_area)
    if key not in cache:
        cache[key] = cv2.MSER_create(delta=delta, min_area=min_area, max_area=max_area)
    return cache[key]


def mser_candidates(gray, mser_cfg):
    """MSER: eşik değişse de şeklini koruyan (kararlı) bölgelerin kutuları. Alan = bölgenin piksel sayısı.
    scale (yoksa 1): MSER küçültülmüş gri görüntüde çalışır; min_area / max_area tam boyut pikseliyle verilir
    ve ölçeğe çevrilir; kutular ve alanlar tam boyuta geri taşınır. scale = 1 iken eski hesapla birebir aynıdır."""
    scale = float(mser_cfg.get("scale", 1))
    if scale == 1:
        m = _mser(int(mser_cfg["delta"]), int(mser_cfg["min_area"]), int(mser_cfg["max_area"]))
        regions, bboxes = m.detectRegions(gray)
        boxes = [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h in bboxes]
        return boxes, [len(r) for r in regions]
    return _mser_scaled(gray, mser_cfg, scale)


def _mser_scaled(gray, mser_cfg, scale):
    """MSER küçültülmüş gri görüntüde; kutular ve alanlar tam boyuta geri taşınır."""
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    m = _mser(int(mser_cfg["delta"]), max(1, int(round(mser_cfg["min_area"] * scale * scale))),
              max(2, int(round(mser_cfg["max_area"] * scale * scale))))
    regions, bboxes = m.detectRegions(small)
    h, w = gray.shape[:2]
    boxes = [[int(round(x / scale)), int(round(y / scale)),
              min(w, int(round((x + bw) / scale))), min(h, int(round((y + bh) / scale)))] for x, y, bw, bh in bboxes]
    return boxes, [len(r) / (scale * scale) for r in regions]


def _band_rows(band, offset_y, h):
    """Bant (tam karenin y'si) kırpılmış görüntüde: (merkez alt, merkez üst, şerit başı, şerit sonu)."""
    y0, y1 = band["y_min"] - offset_y, band["y_max"] - offset_y
    return y0, y1, max(0, int(y0 - band["margin"])), min(h, int(y1 + band["margin"]))


def _small_in_band(boxes, y0, y1, max_long):
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    yc = (b[:, 1] + b[:, 3]) / 2
    long_side = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    return (yc >= y0) & (yc <= y1) & (long_side <= max_long)


def mser_hybrid_jobs(gray, mser_cfg, offset_y):
    """Karma MSER (iki iş): (1) bütün görüntüde mser_cfg["scale"] boyutunda, (2) ufuk bandında tam boyutta.
    Bölüşüm (çift aday olmasın): merkezi bantta VE uzun kenarı <= max_long olan kutular tam boyuttan, diğerleri
    küçük boyuttan. Bant tam karenin y'siyle verilir; offset_y = ROI'nin üst kenarı."""
    band = mser_cfg["full_band"]
    h = gray.shape[0]
    y0, y1, r0, r1 = _band_rows(band, offset_y, h)

    def scaled_outside():
        boxes, areas = _mser_scaled(gray, mser_cfg, float(mser_cfg["scale"]))
        if not boxes:
            return boxes, areas
        keep = ~_small_in_band(boxes, y0, y1, band["max_long"])
        return [b for b, k in zip(boxes, keep) if k], [a for a, k in zip(areas, keep) if k]

    def full_in_band():
        if r1 <= r0:
            return [], []
        boxes, areas = mser_candidates(gray[r0:r1], dict(mser_cfg, scale=1))
        boxes = [[b[0], b[1] + r0, b[2], b[3] + r0] for b in boxes]
        if not boxes:
            return boxes, areas
        keep = _small_in_band(boxes, y0, y1, band["max_long"])
        return [b for b, k in zip(boxes, keep) if k], [a for a, k in zip(areas, keep) if k]
    return [scaled_outside, full_in_band]


def gray_candidates(hsv, gray_cfg):
    """Gri maske: düşük doygunluklu ve parlak pikseller (levhanın beyaz-gri zemini). Alan = lekenin piksel sayısı."""
    mask = ((hsv[..., 1] <= gray_cfg["s_max"]) & (hsv[..., 2] >= gray_cfg["v_min"])).astype(np.uint8)
    return component_boxes(mask)


def hiz30_jobs(gray, hsv, cfg, offset_y=0):
    """30 levhası adaylarını üreten işler, birleştirme sırasıyla (kenar, MSER, gri maske; ayarda açık olanlar).
    Her iş argümansız çağrılır ve (kutular, alanlar) döndürür. detect() bunları aynı anda da çalıştırabilir.
    Karma MSER açıksa (mser.scale != 1 ve mser.full_band.enabled) MSER iki iş olur. offset_y: ROI'nin üst kenarı."""
    c = cfg["hiz_30_candidates"]
    jobs = []
    if "edge" in c["methods"]:
        jobs.append(lambda: edge_candidates(gray, c["edge"]))
    if "mser" in c["methods"]:
        m = c["mser"]
        if float(m.get("scale", 1)) != 1 and m.get("full_band", {}).get("enabled", False):
            jobs += mser_hybrid_jobs(gray, m, offset_y)
        else:
            jobs.append(lambda: mser_candidates(gray, m))
    if "gray_mask" in c["methods"]:
        jobs.append(lambda: gray_candidates(hsv, c["gray_mask"]))
    return jobs


def hiz30_candidates(gray, hsv, cfg):
    """30 levhası adayları: ayardaki yöntemlerin (kenar, MSER, gri maske) birleşimi, sırayla."""
    boxes, areas = [], []
    for job in hiz30_jobs(gray, hsv, cfg):
        b, a = job()
        boxes += b
        areas += a
    return boxes, areas
