"""Tespit değerlendirmesi: IoU, kutu eşleştirme, precision/recall/F1.
Kutu formatı her yerde [x1, y1, x2, y2] (etiket dosyalarıyla aynı)."""


def iou(a, b):
    """İki kutunun IoU değeri (0..1)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def containment(a, b):
    """Kesişim / KÜÇÜK kutunun alanı: 0 = hiç değmiyor, 1 = küçük kutu büyüğün tamamen içinde.
    IoU'dan farkı: büyük bir kutunun içindeki küçük kutuda IoU küçük çıkar, bu ölçü 1 çıkar."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


NMS_IOU = 0.5        # bu kadar örtüşen iki kutu "aynı nesne" sayılır
NMS_CONTAIN = 0.7    # ya da küçük kutunun en az bu kadarı büyüğün içindeyse


def nms(boxes, scores, iou_thr=NMS_IOU, contain_thr=NMS_CONTAIN):
    """Non-Maximum Suppression: örtüşen kutulardan en yüksek skorluyu tutar.
    Kutular skora göre büyükten küçüğe gezilir; daha önce tutulan bir kutuyla
    (IoU >= iou_thr ya da içerme >= contain_thr) örtüşen kutu atılır.
    Sınıfa bakmaz: aynı yerde iki farklı levha olamaz.
    Dönüş: tutulan kutuların indeksleri (skor sırasıyla)."""
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[k]) < iou_thr and containment(boxes[i], boxes[k]) < contain_thr
               for k in keep):
            keep.append(i)
    return keep

def match_boxes(gt_boxes, det_boxes, thr=0.5):
    """Etiket ve tespit kutularını birebir eşleştirir (en yüksek IoU önce).
    Dönüş: tp, fp, fn, eşleşmeler [(gt_idx, det_idx, iou), ...]"""
    pairs = []
    for i, g in enumerate(gt_boxes):
        for j, d in enumerate(det_boxes):
            v = iou(g, d)
            if v >= thr:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)

    used_g, used_d, matches = set(), set(), []
    for v, i, j in pairs:
        if i in used_g or j in used_d:
            continue
        used_g.add(i)
        used_d.add(j)
        matches.append((i, j, v))

    tp = len(matches)
    return tp, len(det_boxes) - tp, len(gt_boxes) - tp, matches


def precision_recall_f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


if __name__ == "__main__":
    # Küçük elle kontrol
    print(round(iou([0, 0, 10, 10], [5, 5, 15, 15]), 3))   # beklenen: 0.143

    gt  = [[100, 100, 140, 140], [300, 300, 330, 330]]       # 2 gerçek levha
    det = [[102, 98, 141, 139], [500, 500, 520, 520]]        # 1 doğru, 1 yanlış tespit
    tp, fp, fn, m = match_boxes(gt, det)
    print(tp, fp, fn, m)                                     # beklenen: 1 1 1 [(0, 0, 0.863...)]
    print(precision_recall_f1(tp, fp, fn))                   # beklenen: (0.5, 0.5, 0.5)
    