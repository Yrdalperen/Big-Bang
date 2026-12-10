"""src/image_processing birim testleri.

Veri setinden hiçbir kare kullanılmaz: bütün görüntüler burada çizilir (yapay).
Amaç, kodun doğru çalıştığını kontrol etmek; başarı ölçmek değil.

Çalıştırma (repo kökünden):  python -m unittest discover -s test -v
"""
import copy
import unittest

import cv2
import numpy as np

from src.image_processing.config import load_config
from src.image_processing.detect import (GROUPS, apply_filters, dedupe_mask, detect, detect_unfiltered,
                                         filter_min_side, generate_candidates, shape_mask)
from src.image_processing.masks import (blue_candidates, blue_mask, group_boxes, hiz30_candidates,
                                        red_candidates, red_mask)
from src.image_processing.preprocess import prepare, roi_bounds, shift_boxes

GRAY_BG = (90, 90, 90)          # BGR: doygunluğu düşük, koyu gri zemin
RED = (0, 0, 200)               # BGR -> H 0, S 255, V 200
BLUE = (200, 0, 0)              # BGR -> H 120, S 255, V 200
WHITE = (240, 240, 240)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def canvas(w=320, h=240, color=GRAY_BG):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = color
    return img


def octagon(cx, cy, r):
    pts = [(cx + r * np.cos(np.pi / 8 + k * np.pi / 4), cy + r * np.sin(np.pi / 8 + k * np.pi / 4)) for k in range(8)]
    return np.array(pts, np.int32)


class TestConfig(unittest.TestCase):
    def test_required_keys(self):
        cfg = load_config()
        for key in ("color_masks", "morphology", "hiz_30_candidates", "preprocess", "filters"):
            self.assertIn(key, cfg)
        self.assertIn("grouping", cfg["color_masks"]["blue"])


class TestPreprocess(unittest.TestCase):
    def test_shapes_and_offset(self):
        p = prepare(canvas())
        self.assertEqual(p["hsv"].shape, (240, 320, 3))
        self.assertEqual(p["gray"].shape, (240, 320))
        self.assertEqual(p["offset"], (0, 0))          # ROI kapalı

    def test_bgra_input(self):
        img = cv2.cvtColor(canvas(), cv2.COLOR_BGR2BGRA)
        self.assertEqual(prepare(img)["bgr"].shape[2], 3)

    def test_roi_crop_and_shift(self):
        cfg = copy.deepcopy(load_config())
        cfg["preprocess"]["roi"].update(enabled=True, x_min=0.5, x_max=1.0, y_min=0.25, y_max=0.75)
        self.assertEqual(roi_bounds((240, 320), cfg["preprocess"]["roi"]), (160, 60, 320, 180))
        p = prepare(canvas(), cfg)
        self.assertEqual(p["bgr"].shape[:2], (120, 160))
        self.assertEqual(shift_boxes([[0, 0, 10, 10]], p["offset"]), [[160, 60, 170, 70]])

    def test_clahe_keeps_hue(self):
        cfg = copy.deepcopy(load_config())
        cfg["preprocess"]["clahe"]["enabled"] = True
        img = canvas()
        cv2.fillPoly(img, [octagon(160, 120, 40)], RED)
        a, b = prepare(img)["hsv"], prepare(img, cfg)["hsv"]
        self.assertTrue(np.array_equal(a[..., 0], b[..., 0]))   # H değişmemeli


class TestRed(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_finds_octagon(self):
        img = canvas()
        shape = octagon(160, 120, 40)
        cv2.fillPoly(img, [shape], RED)
        x, y, w, h = cv2.boundingRect(shape)            # çizilen şeklin gerçek sınırı
        boxes, _ = red_candidates(prepare(img)["hsv"], self.cfg)
        self.assertEqual(len(boxes), 1)
        self.assertGreater(iou(boxes[0], [x, y, x + w, y + h]), 0.9)

    def test_red_hue_wraps_around(self):
        # H ~ 175 (morumsu kırmızı) da kırmızı sayılmalı (iki H aralığı)
        hsv = np.full((20, 20, 3), (175, 200, 200), np.uint8)
        self.assertEqual(red_mask(hsv, self.cfg).sum(), 400)

    def test_ignores_green_and_dark(self):
        img = canvas()
        cv2.rectangle(img, (20, 20), (80, 80), (0, 200, 0), -1)      # yeşil
        cv2.rectangle(img, (200, 20), (260, 80), (0, 0, 50), -1)     # çok karanlık kırmızı (V < 80)
        self.assertEqual(red_candidates(prepare(img)["hsv"], self.cfg)[0], [])


class TestBlue(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_three_parts_grouped_into_one(self):
        # Yaya geçidi gibi: mavi kare, ortasındaki beyaz üçgen onu parçalara böler
        img = canvas()
        cv2.rectangle(img, (120, 80), (200, 160), BLUE, -1)
        # Gerçek levhadaki gibi: üçgenin tepesi üst kenara, tabanı yan kenarlara değer -> mavi 3 parça olur
        tri = np.array([(160, 79), (119, 150), (201, 150)], np.int32)
        cv2.fillPoly(img, [tri], WHITE)
        p = prepare(img)
        n_parts = cv2.connectedComponents(blue_mask(p["hsv"], self.cfg), connectivity=8)[0] - 1
        self.assertGreaterEqual(n_parts, 2)              # gerçekten parçalara bölünmüş olmalı
        boxes, _ = blue_candidates(p["hsv"], self.cfg)
        self.assertTrue(any(iou(b, [120, 80, 201, 161]) > 0.9 for b in boxes))

    def test_far_parts_not_grouped(self):
        boxes, _ = group_boxes([[0, 0, 10, 10], [100, 100, 110, 110]], alpha=0.5)
        self.assertEqual(len(boxes), 2)

    def test_empty_frame(self):
        self.assertEqual(blue_candidates(prepare(canvas())["hsv"], self.cfg)[0], [])


class TestHiz30(unittest.TestCase):
    def test_white_sign_found(self):
        img = canvas()
        cv2.rectangle(img, (130, 60), (190, 180), WHITE, -1)
        cv2.rectangle(img, (130, 60), (190, 180), (20, 20, 20), 2)
        cv2.putText(img, "30", (138, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
        p = prepare(img)
        boxes, _ = hiz30_candidates(p["gray"], p["hsv"], load_config())
        self.assertTrue(any(iou(b, [130, 60, 191, 181]) > 0.8 for b in boxes))


class TestDetect(unittest.TestCase):
    def test_output_format(self):
        img = canvas()
        cv2.fillPoly(img, [octagon(160, 120, 40)], RED)
        boxes = detect(img)
        self.assertIsInstance(boxes, list)
        for b in boxes:
            self.assertEqual(len(b), 4)
            self.assertTrue(all(isinstance(v, int) for v in b))
            self.assertLess(b[0], b[2])
            self.assertLess(b[1], b[3])

    def test_red_sign_found(self):
        img = canvas()
        shape = octagon(160, 120, 40)
        cv2.fillPoly(img, [shape], RED)
        x, y, w, h = cv2.boundingRect(shape)
        self.assertTrue(any(iou(b, [x, y, x + w, y + h]) > 0.9 for b in detect(img)))

    def test_empty_frame(self):
        self.assertEqual(detect(canvas()), [])

    def test_small_candidate_dropped(self):
        img = canvas()
        cv2.rectangle(img, (100, 100), (109, 109), RED, -1)       # 10 x 10 px kırmızı leke
        small = [100, 100, 110, 110]
        self.assertIn(small, detect_unfiltered(img))                # aday üretiliyor
        self.assertNotIn(small, detect(img))                        # ama 20 px filtresi atıyor

    def test_min_side_from_config(self):
        cfg = copy.deepcopy(load_config())
        img = canvas()
        cv2.rectangle(img, (100, 100), (109, 109), RED, -1)
        cfg["filters"]["min_side"] = 0
        self.assertIn([100, 100, 110, 110], detect(img, cfg))
        cfg["filters"]["min_side"] = 50
        self.assertEqual(detect(img, cfg), [])

    def test_filter_min_side_edge(self):
        boxes = [[0, 0, 20, 40], [0, 0, 19, 40], [0, 0, 40, 19]]
        self.assertEqual(filter_min_side(boxes, 20), [[0, 0, 20, 40]])   # tam 20 kalır

    def test_groups_and_roi_coordinates(self):
        cfg = copy.deepcopy(load_config())
        cfg["preprocess"]["roi"].update(enabled=True, x_min=0.25, x_max=1.0, y_min=0.0, y_max=1.0)
        img = canvas()
        shape = octagon(200, 120, 40)
        cv2.fillPoly(img, [shape], RED)
        x, y, w, h = cv2.boundingRect(shape)
        groups = generate_candidates(img, cfg)
        self.assertEqual(set(groups), {"red", "blue", "hiz_30"})
        # ROI açıkken de kutu tam karenin koordinatında dönmeli
        self.assertTrue(any(iou(b, [x, y, x + w, y + h]) > 0.9 for b in groups["red"]["boxes"]))


class TestAreas(unittest.TestCase):
    """Bölge alanları (doluluk filtresi için): kutu sayısıyla aynı uzunlukta ve doğru değerde mi?"""

    def setUp(self):
        self.cfg = load_config()

    def test_red_square_area_and_fill(self):
        img = canvas()
        cv2.rectangle(img, (100, 100), (139, 139), RED, -1)            # 40 x 40 dolu kare
        boxes, areas = red_candidates(prepare(img)["hsv"], self.cfg)
        i = boxes.index([100, 100, 140, 140])
        self.assertEqual(areas[i], 1600)                                # doluluk = 1600 / 1600 = 1,0

    def test_red_area_equals_mask_pixels(self):
        # Alan = maskedeki piksel sayısı, birebir (tahmini eşik yok)
        img = canvas()
        cv2.rectangle(img, (100, 100), (139, 139), RED, 2)             # içi boş çerçeve, tek leke
        hsv = prepare(img)["hsv"]
        boxes, areas = red_candidates(hsv, self.cfg)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(areas[0], cv2.countNonZero(red_mask(hsv, self.cfg)))

    def test_ring_fill_lower_than_filled(self):
        # Aynı boyda içi boş çerçevenin doluluğu, dolu karenin doluluğunun yarısından az olmalı
        def fill(thickness):
            img = canvas()
            cv2.rectangle(img, (100, 100), (139, 139), RED, thickness)
            boxes, areas = red_candidates(prepare(img)["hsv"], self.cfg)
            b = boxes[0]
            return areas[0] / ((b[2] - b[0]) * (b[3] - b[1]))
        self.assertLess(fill(2), 0.5 * fill(-1))                        # -1 = dolu kare

    def test_group_area_is_sum_of_parts(self):
        boxes, areas = group_boxes([[0, 0, 10, 10], [12, 0, 22, 10]], alpha=0.5, areas=[30, 40])
        self.assertEqual(boxes, [[0, 0, 22, 10]])
        self.assertEqual(areas, [70])

    def test_lengths_match(self):
        img = canvas()
        cv2.fillPoly(img, [octagon(160, 120, 40)], RED)
        cv2.rectangle(img, (20, 20), (80, 140), WHITE, -1)
        groups = generate_candidates(img, self.cfg)
        for g in groups.values():
            self.assertEqual(len(g["boxes"]), len(g["areas"]))
            for b, a in zip(g["boxes"], g["areas"]):
                self.assertGreaterEqual(a, 0)
                self.assertLessEqual(a, (b[2] - b[0]) * (b[3] - b[1]))   # alan kutudan büyük olamaz


class TestFilters(unittest.TestCase):
    """Aday filtreleri (boyut, en-boy, doluluk, tekrar). Eşikler testin içinde açıkça verilir,
    böylece testler JSON'daki ölçülmüş değerler değişince bozulmaz."""

    F = {"min_side": 20, "border_tol": 0,
         "max_long": {"red": 200, "blue": 200, "hiz_30": 200},
         "aspect": {"red": [0.5, 2.0], "blue": [0.5, 2.0], "hiz_30": [0.5, 2.0]},
         "min_extent": {"red": 0.2, "blue": 0.2, "hiz_30": None},
         "dedupe_iou": 0.97}
    W, H = 640, 480

    def keep(self, name, boxes, areas):
        return shape_mask(name, np.array(boxes), areas, self.F, self.W, self.H).tolist()

    def test_config_has_all_filter_keys(self):
        f = load_config()["filters"]
        for k in ("min_side", "border_tol", "max_long", "aspect", "min_extent", "dedupe_iou"):
            self.assertIn(k, f)
        for k in ("max_long", "aspect", "min_extent"):
            self.assertEqual(set(f[k]), set(GROUPS))

    def test_size(self):
        # uzun kenar 250 > 200 atılır, 150 kalır
        self.assertEqual(self.keep("red", [[10, 10, 260, 260], [10, 10, 160, 160]], [62500, 22500]), [False, True])

    def test_aspect_inner_thin_dropped_border_kept(self):
        # 20 x 100 (en-boy 0,2): karenin içindeyse atılır, sol kenara değiyorsa (kesik levha) kalır
        boxes = [[100, 100, 120, 200], [0, 100, 20, 200]]
        self.assertEqual(self.keep("red", boxes, [2000, 2000]), [False, True])

    def test_extent(self):
        # 50 x 50 kutuda 100 piksel (doluluk 0,04) atılır, 2.000 piksel (0,8) kalır
        self.assertEqual(self.keep("red", [[10, 10, 60, 60]] * 2, [100, 2000]), [False, True])

    def test_extent_not_used_for_hiz30(self):
        self.assertEqual(self.keep("hiz_30", [[10, 10, 60, 60]], [0]), [True])

    def test_dedupe(self):
        same = [[10, 10, 50, 50], [10, 10, 50, 50]]
        self.assertEqual(dedupe_mask(np.array(same), 0.97).tolist(), [True, False])   # ilki kalır
        shifted = [[10, 10, 50, 50], [11, 10, 51, 50]]                              # IoU 0,951
        self.assertEqual(dedupe_mask(np.array(shifted), 0.97).tolist(), [True, True])
        self.assertEqual(dedupe_mask(np.array(shifted), 0.95).tolist(), [True, False])

    def test_dedupe_only_within_group(self):
        groups = {"red": {"boxes": [[10, 10, 50, 50]], "areas": [1600]},
                  "blue": {"boxes": [], "areas": []},
                  "hiz_30": {"boxes": [[10, 10, 50, 50]], "areas": [1600]}}
        cfg = {"filters": self.F}
        self.assertEqual(len(apply_filters(groups, cfg, (self.H, self.W))), 2)       # farklı gruplar: ikisi de kalır

    def test_detect_drops_giant_red_region(self):
        cfg = copy.deepcopy(load_config())
        cfg["filters"].update(self.F)
        img = canvas(640, 480)
        cv2.rectangle(img, (100, 100), (349, 349), RED, -1)                        # 250 x 250 dolu kırmızı
        self.assertEqual(detect(img, cfg), [])
        cfg["filters"]["max_long"] = {"red": 300, "blue": 300, "hiz_30": 300}
        self.assertIn([100, 100, 350, 350], detect(img, cfg))


if __name__ == "__main__":
    unittest.main()
