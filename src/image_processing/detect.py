"""Trafik levhası aday tespiti: projenin detect() giriş noktası.

Değerlendirme ve hat betikleri bu fonksiyonu `src.image_processing.detect:detect` adıyla çağırır
(src/evaluation/eval_detection.py, src/integration/pipeline.py).

Adımlar:
  1) Kare hazırlama: kanal düzeltme, ROI, BGR -> HSV ve gri        [ayar: preprocess]
  2) Adaylar: kırmızı, mavi, 30 (kenar + MSER + gri maske)          [ayar: color_masks, hiz_30_candidates]
     parallel: true ise bu beş iş iş parçacıklarıyla aynı anda çalışır; sonuçlar her zaman aynı sırayla
     (kırmızı, mavi, kenar, MSER, gri) birleştirilir, yani adaylar seri çalışmayla birebir aynıdır.
  3) Kutular tam karenin koordinatlarına taşınır (ROI kapalıyken etkisiz)
  4) Filtreler, her renk grubu için ayrı eşikle                     [ayar: filters]
     a) min_side:   kısa kenarı bu değerden küçük adaylar atılır
     b) max_long:   uzun kenarı bu değerden büyük adaylar atılır (gökyüzü, yarım kare)
     c) aspect:     en-boy (genişlik / yükseklik) aralığın dışındakiler atılır; kare kenarına
                    (border_tol piksel içinde) değen adaylar muaf, çünkü kenarda kesilen levha ince görünür
     d) min_extent: doluluğu (bölge alanı / kutu alanı) bu değerden düşük adaylar atılır; null = uygulanmaz
     e) dedupe_iou: aynı grupta kendinden ÖNCE gelen bir kutuyla IoU >= eşik veren kutu atılır (tekrar)
  5) Bütün gruplar için ortak filtreler                              [ayar: filters]
     f) position:   konum. Kutu merkezi (yc) bant içinde olmalı ve oran = uzun kenar / (|yc - ufuk| + c)
                    en az min_ratio olmalı: ufuktan uzak ama küçük aday levha olamaz (gökyüzü, yol yüzeyi).
                    Ufuk = kamera eğimi 0 olduğu için kare yüksekliğinin yarısı. enabled: false ile kapanır.
                    Eşikler piksel cinsinden ve frame_size boyutundaki kamera için ölçüldü: başka boyutta kare
                    gelirse sessizce levha atmasın diye hata verilir (FrameSizeError).
     g) cross_group_dedupe: true ise tekrar kuralı (e) gruplar arasında da uygulanır: aynı kutuyu iki grup
                    bulduysa özellik çıkarma iki kez yapılmasın. Sıra kırmızı, mavi, 30; önce gelen kalır.
     f ve g anahtarları JSON'da yoksa kapalı sayılır (eski ayar dosyalarıyla da çalışsın diye).
  6) Aday azaltma anahtarları (varsayılan KAPALI; JSON'da yoksa da kapalı)        [ayar: filters]
     h) dedupe_larger: açıkken grup içi tekrar kuralı (e) değişir: örtüşenlerden (IoU >= iou) sırada önce
                    gelen değil BÜYÜK kutu kalır (kendi eşiğiyle; dedupe_iou yerine).
     i) sign_color: açıkken verilen gruplarda (groups) kutu içindeki "levha rengi" pikselleri oranı min_ratio'nun
                    altındaki aday atılır. Levha rengi = beyaz (S <= white[0], V >= white[1]) ya da kırmızı ya da
                    mavi (color_masks eşikleri). Renk maskesi aday işleriyle birlikte, ayrı bir iş olarak hesaplanır.
     j) containment: açıkken aynı grupta bir kutu başka bir kutunun tamamen içindeyse ve iç alan / dış alan >= ratio
                    ise içteki küçük kutu atılır.
     Sıra: e/h -> g -> i -> j. ÖLÇÜLEN ve val'de bir kez kontrol edilen yalnızca şu üç birleşim:
       1) dedupe_larger + sign_color               2) 1 + containment               3) dedupe_larger tek başına
     Başka birleşimler ölçülmedi. Sonuçlar: image_processing_rationale.md ("Aday azaltma denemeleri").

Kutu biçimi: [x1, y1, x2, y2], piksel, tam sayı; x2 ve y2 kutunun dışındaki ilk piksel.
Bütün sayılar experiments/configs/image_processing.json dosyasından gelir. Eşiklerin nasıl
seçildiği: experiments/configs/image_processing_rationale.md ("Aday filtreleri"),
experiments/scripts/measure_filters.py (aynı fonksiyonları kullanır).
"""
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from src.image_processing.config import load_config
from src.image_processing.masks import blue_candidates, hiz30_jobs, red_candidates
from src.image_processing.preprocess import prepare, shift_boxes

GROUPS = ("red", "blue", "hiz_30")


_pool = None
_pool_size = 0
_pool_lock = threading.Lock()


def _get_pool(n_workers):
    """Aday üretimi için iş parçacığı havuzu: programda bir kez kurulur, her karede yeniden kurulmaz.
    İş sayısı artarsa (ör. renk filtresi açıldı) daha büyük bir havuz kurulur: işler sırada beklemesin."""
    global _pool, _pool_size
    with _pool_lock:
        if _pool is None or _pool_size < n_workers:
            old = _pool
            _pool = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="detect")
            _pool_size = n_workers
            if old is not None:
                old.shutdown(wait=False)
    return _pool


def candidate_jobs(p, cfg):
    """Aday üreten işler, birleştirme sırasıyla: [(grup, iş), ...]. Her iş (kutular, alanlar) döndürür."""
    jobs = [("red", lambda: red_candidates(p["hsv"], cfg)),
            ("blue", lambda: blue_candidates(p["hsv"], cfg))]
    return jobs + [("hiz_30", job) for job in hiz30_jobs(p["gray"], p["hsv"], cfg, p["offset"][1])]


def generate_candidates(img_bgr, cfg=None):
    """Filtresiz adaylar, renk grubuna göre ayrı:
    {"red": {"boxes": [...], "areas": [...]}, "blue": {...}, "hiz_30": {...}}.
    Gruplar ayrı tutulur, çünkü filtre eşikleri her grup için ayrı.
    areas[i] = i. adayın bölge alanı (piksel); doluluk = alan / kutu alanı.
    parallel: true ise işler aynı anda çalışır; sonuç seri çalışmayla birebir aynıdır."""
    return _generate(img_bgr, cfg or load_config())[0]


def _generate(img_bgr, cfg):
    """generate_candidates + (sign_color açıksa) levha rengi tablosu: (gruplar, renk ya da None).
    Renk maskesi aday işlerinin yanında ayrı bir iş olarak çalışır (paralelde aynı anda)."""
    check_frame_size(hybrid_band(cfg), img_bgr.shape[1], img_bgr.shape[0],
                     "Karma MSER'in bandı", "hiz_30_candidates.mser.full_band")
    p = prepare(img_bgr, cfg)
    jobs = candidate_jobs(p, cfg)
    sc = cfg["filters"].get("sign_color")
    if sc and sc.get("enabled", False):
        jobs = jobs + [(_COLOR_JOB, lambda: sign_color_table(p["hsv"], cfg))]
    if cfg.get("parallel", False) and len(jobs) > 1:
        pool = _get_pool(len(jobs))
        futures = [(name, pool.submit(job)) for name, job in jobs]
        results = [(name, f.result()) for name, f in futures]       # gönderildiği sırayla toplanır
    else:
        results = [(name, job()) for name, job in jobs]
    groups = {name: ([], []) for name in GROUPS}
    color = None
    for name, res in results:
        if name == _COLOR_JOB:
            color = (res, p["offset"])
            continue
        boxes, areas = res
        groups[name][0].extend(boxes)
        groups[name][1].extend(areas)
    return ({name: {"boxes": shift_boxes(boxes, p["offset"]), "areas": list(areas)}
             for name, (boxes, areas) in groups.items()}, color)


_COLOR_JOB = "_sign_color"


def sign_color_table(hsv, cfg):
    """Levha rengi maskesinin toplam tablosu (cv2.integral). Levha rengi = beyaz (S <= white[0], V >= white[1])
    YA DA kırmızı YA DA mavi (color_masks eşikleri). hsv: prepare()'in (ROI'ye kırpılmış) HSV görüntüsü."""
    s_max, v_min = cfg["filters"]["sign_color"]["white"]
    m = cv2.inRange(hsv, (0, 0, v_min), (179, s_max, 255))
    for name in ("red", "blue"):
        c = cfg["color_masks"][name]
        for lo, hi in c["h_ranges"]:
            m |= cv2.inRange(hsv, (lo, c["s_min"], c["v_min"]), (hi, 255, 255))
    return cv2.integral((m > 0).astype(np.uint8))


def sign_color_ratio(color, boxes):
    """Kutu içindeki levha rengi piksellerinin oranı. color = (toplam tablo, offset); kutular tam kare koordinatında."""
    ii, (ox, oy) = color
    h, w = ii.shape[0] - 1, ii.shape[1] - 1
    b = np.asarray(boxes, np.int64).reshape(-1, 4) - np.array([ox, oy, ox, oy])
    x1, y1 = np.clip(b[:, 0], 0, w), np.clip(b[:, 1], 0, h)
    x2, y2 = np.clip(b[:, 2], 0, w), np.clip(b[:, 3], 0, h)
    inside = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
    return inside / np.maximum((x2 - x1) * (y2 - y1), 1)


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


class FrameSizeError(ValueError):
    """Konum filtresi açıkken, eşiklerin ölçüldüğü boyuttan farklı bir kare geldi."""


def check_frame_size(p, img_w, img_h, what="Konum filtresinin eşikleri", key="filters.position"):
    """Piksel cinsinden ölçülmüş bir ayar açıksa (p["enabled"]) kare boyutu, ölçüldüğü boyutla (p["frame_size"])
    aynı olmalı: başka kamerada sessizce levha kaybettirmesin."""
    if p and p["enabled"] and [img_w, img_h] != list(p["frame_size"]):
        fw, fh = p["frame_size"]
        raise FrameSizeError(f"{what} {fw}x{fh} kare için ölçüldü, gelen kare {img_w}x{img_h}. "
                             f"Bu kamerada yeniden ölçün ya da {key}.enabled = false yapın.")


def hybrid_band(cfg):
    """Karma MSER'in bandı (açık değilse None): mser.scale != 1 ve mser.full_band.enabled."""
    m = cfg["hiz_30_candidates"]["mser"]
    band = m.get("full_band")
    return band if band and band.get("enabled", False) and float(m.get("scale", 1)) != 1 else None


def position_mask(boxes, p):
    """Konum filtresi (f). p = filters.position; None ya da enabled: false ise hepsi kalır."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    if not p or not p["enabled"]:
        return np.ones(len(b), bool)
    yc = (b[:, 1] + b[:, 3]) / 2
    long_side = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    lo, hi = p["band"]
    with np.errstate(divide="ignore"):                 # c = 0 ve tam ufuktaki kutu: oran sonsuz, kalır
        ratio = long_side / (np.abs(yc - p["horizon_y"]) + p["c"])
    return (yc >= lo) & (yc <= hi) & (ratio >= p["min_ratio"])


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


def dedupe_larger_mask(boxes, thr):
    """Tekrar kuralı, büyük kutuyu tutan hali (h): kutular alana göre büyükten küçüğe dizilir (eşit alanda
    bugünkü sıra korunur), sonra dedupe_mask: örtüşenlerden (IoU >= thr) büyük olan kalır."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    if len(b) < 2:
        return np.ones(len(b), bool)
    order = np.argsort(-((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])), kind="stable")
    out = np.empty(len(b), bool)
    out[order] = dedupe_mask(b[order], thr)
    return out


def containment_mask(boxes, gids, keep, ratio):
    """İç içe kutular (j), aynı grupta: bir kutu başka bir kutunun TAMAMEN içindeyse (kenarlar dahil) ve
    iç alan / dış alan >= ratio ise içteki küçük kutu atılır. Kararlar aynı anda, keep'teki kutulara göre.
    Dönüş: atılacaklar maskesi."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    gids = np.asarray(gids)
    out = np.zeros(len(boxes), bool)
    for gi in np.unique(gids[keep]) if keep.any() else []:
        ii = np.where(keep & (gids == gi))[0]
        if len(ii) < 2:
            continue
        b = boxes[ii].astype(np.float64)
        inside = ((b[:, None, 0] >= b[None, :, 0]) & (b[:, None, 1] >= b[None, :, 1]) &
                  (b[:, None, 2] <= b[None, :, 2]) & (b[:, None, 3] <= b[None, :, 3]))   # [i, j]: i, j'nin içinde
        ar = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        rel = inside & (ar[:, None] < ar[None, :]) & (ar[:, None] >= ratio * ar[None, :])
        out[ii] = rel.any(axis=1)
    return out


def candidate_mask(gids, boxes, areas, f, img_w, img_h):
    """Kareye bağlı olmayan filtreler (a-d grup başına, f ortak). gids[i] = i. adayın grup sırası
    (GROUPS içindeki). Birden çok karenin adayları birlikte verilebilir (ölçüm betiği böyle kullanır)."""
    gids = np.asarray(gids)
    boxes = np.asarray(boxes).reshape(-1, 4)
    areas = np.asarray(areas, np.float64).reshape(-1)
    keep = np.zeros(len(gids), bool)
    for gi, name in enumerate(GROUPS):
        g = gids == gi
        if g.any():
            keep[g] = shape_mask(name, boxes[g], areas[g], f, img_w, img_h)
    check_frame_size(f.get("position"), img_w, img_h)
    return keep & position_mask(boxes, f.get("position"))


def dedupe_frame(gids, boxes, keep, f):
    """Bir karenin adaylarında tekrar: önce grup içinde (e; dedupe_larger açıksa h), sonra açıksa gruplar
    arasında (g). Adaylar grup sırasıyla (kırmızı, mavi, 30) dizili olmalı. Dönüş: yeni maske."""
    gids = np.asarray(gids)
    boxes = np.asarray(boxes).reshape(-1, 4)
    out = np.asarray(keep, bool).copy()
    dl = f.get("dedupe_larger")
    larger = bool(dl and dl.get("enabled", False))
    for gi in range(len(GROUPS)):
        idx = np.where(out & (gids == gi))[0]
        if len(idx) > 1:
            out[idx] = dedupe_larger_mask(boxes[idx], dl["iou"]) if larger else dedupe_mask(boxes[idx], f["dedupe_iou"])
    if f.get("cross_group_dedupe", False):
        idx = np.where(out)[0]
        if len(idx) > 1:
            out[idx] = dedupe_mask(boxes[idx], f["dedupe_iou"])
    return out


def apply_filters(groups, cfg, img_shape, color=None):
    """Filtreleri (a-j) uygular, kalanları tek listede (grup sırasıyla) döndürür.
    color: levha rengi tablosu (sign_color açıksa gerekli; detect() verir)."""
    f = cfg["filters"]
    img_h, img_w = img_shape[:2]
    check_frame_size(f.get("position"), img_w, img_h)     # aday olmasa da: yanlış kamera hemen fark edilsin
    gids, boxes, areas = [], [], []
    for gi, name in enumerate(GROUPS):
        gids += [gi] * len(groups[name]["boxes"])
        boxes += list(groups[name]["boxes"])
        areas += list(groups[name]["areas"])
    if not boxes:
        return []
    gids = np.array(gids)
    b = np.asarray(boxes, np.int64).reshape(-1, 4)
    keep = candidate_mask(gids, b, areas, f, img_w, img_h)
    keep = dedupe_frame(gids, b, keep, f)
    sc = f.get("sign_color")
    if sc and sc.get("enabled", False):
        if color is None:
            raise ValueError("filters.sign_color açık ama levha rengi tablosu verilmedi: detect() kullanın.")
        in_group = np.isin(gids, [GROUPS.index(g) for g in sc["groups"]])
        keep &= ~(in_group & (sign_color_ratio(color, b) < sc["min_ratio"]))
    ct = f.get("containment")
    if ct and ct.get("enabled", False) and keep.sum() > 1:
        keep &= ~containment_mask(b, gids, keep, ct["ratio"])
    return b[keep].tolist()


def detect(img_bgr, cfg=None):
    """Kareden levha adayları: [[x1, y1, x2, y2], ...]."""
    cfg = cfg or load_config()
    groups, color = _generate(img_bgr, cfg)
    return apply_filters(groups, cfg, img_bgr.shape, color)


def detect_unfiltered(img_bgr, cfg=None):
    """Filtresiz bütün adaylar (sadece ölçüm için: filtrelerin kaç levha kaybettirdiğini görmek)."""
    groups = generate_candidates(img_bgr, cfg)
    return [b for name in GROUPS for b in groups[name]["boxes"]]
