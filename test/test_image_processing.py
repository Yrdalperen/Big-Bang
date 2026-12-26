"""src/image_processing birim testleri.

Veri setinden hiçbir kare kullanılmaz: bütün görüntüler burada çizilir (yapay).
Amaç, kodun doğru çalıştığını kontrol etmek; başarı ölçmek değil.

Çalıştırma (repo kökünden):  python -m unittest discover -s test -v
"""
import copy
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from src.image_processing.config import load_config
from src.image_processing.detect import (GROUPS, FrameSizeError, apply_filters, containment_mask, dedupe_frame,
                                         dedupe_larger_mask, dedupe_mask, detect, detect_unfiltered,
                                         filter_min_side, generate_candidates, position_mask, shape_mask,
                                         sign_color_ratio, sign_color_table)
from src.image_processing.masks import (blue_candidates, blue_mask, group_boxes, hiz30_candidates,
                                        mser_candidates, mser_hybrid_jobs, red_candidates, red_mask)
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


def cfg_synthetic():
    """Gerçek ayarların kopyası, kameraya göre ölçülmüş ayarlar KAPALI: konum filtresi, ROI (gökyüzü kırpma) ve
    karma MSER (ufuk bandı tam boyut, gerisi yarım boyut; MSER tam boyuta döner).
    Yapay (küçük) karelerle çalışan testler bunu kullanır: bu iki ayar 1280x720 kamera için ölçüldü; yapay karede
    nesne "gökyüzünde" kalıp atılır ya da üstü kırpılır, farklı boyuttaki kare de hata verir. Böylece bu testler
    sadece kendi işini sınar, ölçümle değişen ayarlara bağlı kalmaz. Konum ve ROI'nin kendisi TestPosition'da
    (gerçek JSON ile, gerçek kamera boyutunda) sınanır."""
    cfg = copy.deepcopy(load_config())
    cfg["filters"]["position"]["enabled"] = False
    cfg["preprocess"]["roi"]["enabled"] = False
    cfg["hiz_30_candidates"]["mser"]["scale"] = 1                  # karma MSER (bant 1280x720 için) kapalı
    cfg["hiz_30_candidates"]["mser"]["full_band"]["enabled"] = False
    return cfg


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
        p = prepare(canvas(), cfg_synthetic())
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
        self.cfg = cfg_synthetic()

    def test_finds_octagon(self):
        img = canvas()
        shape = octagon(160, 120, 40)
        cv2.fillPoly(img, [shape], RED)
        x, y, w, h = cv2.boundingRect(shape)            # çizilen şeklin gerçek sınırı
        boxes, _ = red_candidates(prepare(img, self.cfg)["hsv"], self.cfg)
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
        self.assertEqual(red_candidates(prepare(img, self.cfg)["hsv"], self.cfg)[0], [])


class TestBlue(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg_synthetic()

    def test_three_parts_grouped_into_one(self):
        # Yaya geçidi gibi: mavi kare, ortasındaki beyaz üçgen onu parçalara böler
        img = canvas()
        cv2.rectangle(img, (120, 80), (200, 160), BLUE, -1)
        # Gerçek levhadaki gibi: üçgenin tepesi üst kenara, tabanı yan kenarlara değer -> mavi 3 parça olur
        tri = np.array([(160, 79), (119, 150), (201, 150)], np.int32)
        cv2.fillPoly(img, [tri], WHITE)
        p = prepare(img, self.cfg)
        n_parts = cv2.connectedComponents(blue_mask(p["hsv"], self.cfg), connectivity=8)[0] - 1
        self.assertGreaterEqual(n_parts, 2)              # gerçekten parçalara bölünmüş olmalı
        boxes, _ = blue_candidates(p["hsv"], self.cfg)
        self.assertTrue(any(iou(b, [120, 80, 201, 161]) > 0.9 for b in boxes))

    def test_far_parts_not_grouped(self):
        boxes, _ = group_boxes([[0, 0, 10, 10], [100, 100, 110, 110]], alpha=0.5)
        self.assertEqual(len(boxes), 2)

    def test_empty_frame(self):
        self.assertEqual(blue_candidates(prepare(canvas(), self.cfg)["hsv"], self.cfg)[0], [])


class TestHiz30(unittest.TestCase):
    def test_white_sign_found(self):
        img = canvas()
        cv2.rectangle(img, (130, 60), (190, 180), WHITE, -1)
        cv2.rectangle(img, (130, 60), (190, 180), (20, 20, 20), 2)
        cv2.putText(img, "30", (138, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
        cfg = cfg_synthetic()
        p = prepare(img, cfg)
        boxes, _ = hiz30_candidates(p["gray"], p["hsv"], cfg)
        self.assertTrue(any(iou(b, [130, 60, 191, 181]) > 0.8 for b in boxes))

    def test_mser_scale(self):
        # scale 1 = eski hesap; scale 0,5: küçük görüntüde bulunan kutu tam boyuta geri taşınır
        img = canvas()
        cv2.rectangle(img, (130, 60), (190, 180), WHITE, -1)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = dict(cfg_synthetic()["hiz_30_candidates"]["mser"])
        full, _ = mser_candidates(gray, dict(m, scale=1))
        half, areas = mser_candidates(gray, dict(m, scale=0.5))
        self.assertTrue(any(iou(b, [130, 60, 191, 181]) > 0.9 for b in full))
        self.assertTrue(any(iou(b, [130, 60, 191, 181]) > 0.9 for b in half))
        self.assertTrue(all(0 <= b[0] < b[2] <= 320 and 0 <= b[1] < b[3] <= 240 for b in half))
        self.assertEqual(len(half), len(areas))


class TestDetect(unittest.TestCase):
    def test_output_format(self):
        img = canvas()
        cv2.fillPoly(img, [octagon(160, 120, 40)], RED)
        boxes = detect(img, cfg_synthetic())
        self.assertIsInstance(boxes, list)
        self.assertTrue(boxes, "en az bir kutu dönmeli (boş listeyle geçmesin)")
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
        self.assertTrue(any(iou(b, [x, y, x + w, y + h]) > 0.9 for b in detect(img, cfg_synthetic())))

    def test_empty_frame(self):
        self.assertEqual(detect(canvas(), cfg_synthetic()), [])

    def test_small_candidate_dropped(self):
        img = canvas()
        cv2.rectangle(img, (100, 100), (109, 109), RED, -1)       # 10 x 10 px kırmızı leke
        small = [100, 100, 110, 110]
        self.assertIn(small, detect_unfiltered(img, cfg_synthetic()))   # aday üretiliyor
        self.assertNotIn(small, detect(img, cfg_synthetic()))     # ama 20 px filtresi atıyor

    def test_min_side_from_config(self):
        cfg = cfg_synthetic()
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
        cfg = cfg_synthetic()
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
        self.cfg = cfg_synthetic()

    def test_red_square_area_and_fill(self):
        img = canvas()
        cv2.rectangle(img, (100, 100), (139, 139), RED, -1)            # 40 x 40 dolu kare
        boxes, areas = red_candidates(prepare(img, self.cfg)["hsv"], self.cfg)
        i = boxes.index([100, 100, 140, 140])
        self.assertEqual(areas[i], 1600)                                # doluluk = 1600 / 1600 = 1,0

    def test_red_area_equals_mask_pixels(self):
        # Alan = maskedeki piksel sayısı, birebir (tahmini eşik yok)
        img = canvas()
        cv2.rectangle(img, (100, 100), (139, 139), RED, 2)             # içi boş çerçeve, tek leke
        hsv = prepare(img, self.cfg)["hsv"]
        boxes, areas = red_candidates(hsv, self.cfg)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(areas[0], cv2.countNonZero(red_mask(hsv, self.cfg)))

    def test_ring_fill_lower_than_filled(self):
        # Aynı boyda içi boş çerçevenin doluluğu, dolu karenin doluluğunun yarısından az olmalı
        def fill(thickness):
            img = canvas()
            cv2.rectangle(img, (100, 100), (139, 139), RED, thickness)
            boxes, areas = red_candidates(prepare(img, self.cfg)["hsv"], self.cfg)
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
        cfg = cfg_synthetic()
        cfg["filters"].update(self.F)
        img = canvas(640, 480)
        cv2.rectangle(img, (100, 100), (349, 349), RED, -1)                        # 250 x 250 dolu kırmızı
        self.assertEqual(detect(img, cfg), [])
        cfg["filters"]["max_long"] = {"red": 300, "blue": 300, "hiz_30": 300}
        self.assertIn([100, 100, 350, 350], detect(img, cfg))


class TestPosition(unittest.TestCase):
    """Konum filtresi (f), kare boyutu kontrolü ve gruplar arası tekrar (g). Birim testlerinde eşikler testin
    içinde açıkça verilir; gerçek JSON sadece son testte, gerçek kamera boyutunda kullanılır."""

    P = {"enabled": True, "frame_size": [640, 480], "horizon_y": 240, "c": 0, "band": [100, 380], "min_ratio": 0.25}
    EMPTY = {"red": {"boxes": [], "areas": []}, "blue": {"boxes": [], "areas": []}, "hiz_30": {"boxes": [], "areas": []}}

    def keep(self, boxes, **change):
        return position_mask(np.array(boxes), dict(self.P, **change)).tolist()

    def test_band(self):
        # 40 px kutular, merkez y: 60 (bandın üstü), 240 (ufuk), 400 (bandın altı); oran kapalı
        boxes = [[100, 40, 140, 80], [100, 220, 140, 260], [100, 380, 140, 420]]
        self.assertEqual(self.keep(boxes, min_ratio=0.0), [False, True, False])

    def test_ratio_small_far_dropped_big_kept(self):
        # ufkun 100 px altında: 20 px kutu oran 0,2 < 0,25 atılır; 40 px kutu oran 0,4 kalır
        self.assertEqual(self.keep([[100, 330, 120, 350], [100, 320, 140, 360]]), [False, True])
        # aynı 20 px kutu ufka 60 px uzaktaysa kalır: 20 / 60 = 0,33
        self.assertEqual(self.keep([[100, 290, 120, 310]]), [True])

    def test_c_is_added_to_distance(self):
        # c = 20, 20 px kutu: ufka 60 px -> 20 / 80 = 0,25 sınırda kalır; 61 px -> 20 / 81 atılır
        self.assertEqual(self.keep([[100, 290, 120, 310], [100, 291, 120, 311]], c=20), [True, False])

    def test_c0_box_on_horizon_kept_without_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                   # sıfıra bölme uyarısı hata olsun
            self.assertEqual(self.keep([[100, 230, 120, 250]]), [True])      # merkez tam ufukta: oran sonsuz

    def test_disabled_keeps_all(self):
        boxes = [[100, 40, 140, 80], [100, 330, 120, 350]]
        self.assertEqual(self.keep(boxes, enabled=False), [True, True])
        self.assertEqual(position_mask(np.array(boxes), None).tolist(), [True, True])   # anahtar yoksa kapalı

    def test_frame_size_mismatch_raises(self):
        f = dict(TestFilters.F, position=self.P)                             # eşikler 640x480 için
        with self.assertRaises(FrameSizeError):
            apply_filters(self.EMPTY, {"filters": f}, (720, 1280))           # aday olmasa da hata
        self.assertEqual(apply_filters(self.EMPTY, {"filters": f}, (480, 640)), [])
        off = dict(f, position=dict(self.P, enabled=False))
        self.assertEqual(apply_filters(self.EMPTY, {"filters": off}, (720, 1280)), [])   # kapalıyken kontrol yok

    def test_cross_group_dedupe(self):
        groups = copy.deepcopy(self.EMPTY)
        groups["red"] = {"boxes": [[10, 10, 50, 50]], "areas": [1600]}
        groups["hiz_30"] = {"boxes": [[10, 10, 50, 50]], "areas": [1600]}
        on = dict(TestFilters.F, cross_group_dedupe=True)
        off = dict(TestFilters.F, cross_group_dedupe=False)
        self.assertEqual(apply_filters(groups, {"filters": on}, (480, 640)), [[10, 10, 50, 50]])   # önce gelen kalır
        self.assertEqual(len(apply_filters(groups, {"filters": off}, (480, 640))), 2)

    def test_config_has_position_keys(self):
        f = load_config()["filters"]
        self.assertIn("cross_group_dedupe", f)
        for k in ("enabled", "frame_size", "horizon_y", "c", "band", "min_ratio"):
            self.assertIn(k, f["position"])

    def test_real_config_end_to_end(self):
        """Gerçek JSON (konum + ROI açık), gerçek kamera boyutu: ufuk hizasındaki kırmızı levha bulunur,
        gökyüzündeki bulunmaz."""
        p = load_config()["filters"]["position"]
        fw, fh = p["frame_size"]
        for cy, expected in ((p["horizon_y"], True), (60, False)):
            img = canvas(fw, fh)
            shape = octagon(fw // 2, cy, 20)                                 # ~40 px Dur benzeri
            cv2.fillPoly(img, [shape], RED)
            x, y, w, h = cv2.boundingRect(shape)
            hit = lambda boxes: any(iou(b, [x, y, x + w, y + h]) > 0.9 for b in boxes)
            self.assertEqual(hit(detect(img)), expected, f"merkez y = {cy}")
            self.assertTrue(hit(detect(img, cfg_synthetic())))             # konum ve ROI kapalıyken bulunur: atan bu ikisi


class TestRoiConfig(unittest.TestCase):
    """Gerçek JSON'daki ROI (gökyüzü kırpma): kesir, ölçülen piksel satırına karşılık geliyor mu?"""

    def test_real_roi_bounds(self):
        cfg = load_config()
        roi, p = cfg["preprocess"]["roi"], cfg["filters"]["position"]
        fw, fh = p["frame_size"]
        x1, y1, x2, y2 = roi_bounds((fh, fw), roi)
        self.assertEqual((x1, x2, y2), (0, fw, fh))          # yanlar ve alt kırpılmıyor (levhalar kenarlara kadar iniyor)
        self.assertEqual(y1, 156)                            # ölçülen kesim: üstten 156 satır (gerekçeler: "Gökyüzü kırpma")
        self.assertLess(y1, p["band"][0])                    # kesim, konum bandının üstünde kalmalı

    def test_roi_off_processes_whole_frame(self):
        cfg = cfg_synthetic()
        self.assertEqual(roi_bounds((720, 1280), cfg["preprocess"]["roi"]), (0, 0, 1280, 720))


class TestParallel(unittest.TestCase):
    """Aday üretiminin iş parçacıklarıyla aynı anda çalışması: sonuç seri çalışmayla birebir aynı mı?"""

    @staticmethod
    def scene(shift=0):
        # Her gruptan aday çıksın: kırmızı sekizgen, mavi kare, beyaz "30" levhası
        img = canvas()
        cv2.fillPoly(img, [octagon(70 + shift, 120, 30)], RED)
        cv2.rectangle(img, (130, 90), (180, 140), BLUE, -1)
        cv2.rectangle(img, (220, 60), (280, 180), WHITE, -1)
        cv2.rectangle(img, (220, 60), (280, 180), (20, 20, 20), 2)
        cv2.putText(img, "30", (226, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
        return img

    def cfg(self, parallel):
        cfg = cfg_synthetic()
        cfg["parallel"] = parallel
        return cfg

    def test_config_has_parallel_key(self):
        self.assertIsInstance(load_config()["parallel"], bool)

    def test_parallel_same_as_serial(self):
        img = self.scene()
        seri, paralel = generate_candidates(img, self.cfg(False)), generate_candidates(img, self.cfg(True))
        self.assertEqual(seri, paralel)                               # kutular, alanlar ve SIRALARI aynı
        self.assertTrue(all(seri[g]["boxes"] for g in GROUPS))        # her gruptan aday var (boş karşılaştırma değil)
        self.assertEqual(detect(img, self.cfg(False)), detect(img, self.cfg(True)))

    def test_concurrent_detect_calls(self):
        # detect() iki iş parçacığından aynı anda çağrılınca da her kare kendi doğru sonucunu almalı
        imgs = [self.scene(shift) for shift in (0, 5, 10, 15)] * 5
        cfg = self.cfg(True)
        expected = [detect(img, self.cfg(False)) for img in imgs]
        with ThreadPoolExecutor(max_workers=2) as ex:
            got = list(ex.map(lambda im: detect(im, cfg), imgs))
        self.assertEqual(got, expected)


class TestHybridMser(unittest.TestCase):
    """Karma MSER: bütün görüntü küçük boyutta + ufuk bandı tam boyutta. Bant ve boyutlar testin içinde açıkça
    verilir (320x240 yapay kare); gerçek JSON'daki bant TestRoiConfig benzeri bir testle kontrol edilir."""

    BAND = {"enabled": True, "frame_size": [320, 240], "y_min": 100, "y_max": 140, "margin": 20, "max_long": 30}

    def mser_cfg(self):
        return dict(cfg_synthetic()["hiz_30_candidates"]["mser"], scale=0.5, full_band=dict(self.BAND))

    def test_small_in_band_comes_from_full_size(self):
        # Tek koordinatlı küçük beyaz kare bantta: kutusu tam boyut hassasiyetinde dönmeli (yarım boyut çift sayıya yuvarlar)
        img = canvas()
        cv2.rectangle(img, (101, 111), (115, 125), WHITE, -1)          # 15 x 15, merkez y 118 (bantta)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scaled, full = mser_hybrid_jobs(gray, self.mser_cfg(), 0)
        self.assertIn([101, 111, 116, 126], full()[0])
        self.assertTrue(all(not (100 <= (b[1] + b[3]) / 2 <= 140 and max(b[2] - b[0], b[3] - b[1]) <= 30)
                            for b in scaled()[0]))                    # bantta küçük kutu küçük boyuttan gelmez

    def test_outside_band_comes_from_scaled(self):
        img = canvas()
        cv2.rectangle(img, (200, 20), (260, 80), WHITE, -1)            # bandın dışında, büyük
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scaled, full = mser_hybrid_jobs(gray, self.mser_cfg(), 0)
        self.assertTrue(any(iou(b, [200, 20, 261, 81]) > 0.9 for b in scaled()[0]))
        self.assertFalse(any(iou(b, [200, 20, 261, 81]) > 0.5 for b in full()[0]))   # çift aday yok

    def test_real_config_band(self):
        cfg = load_config()
        m = cfg["hiz_30_candidates"]["mser"]
        self.assertEqual(m["full_band"]["frame_size"], cfg["filters"]["position"]["frame_size"])
        self.assertLessEqual(m["full_band"]["y_min"], cfg["filters"]["position"]["horizon_y"])
        self.assertGreaterEqual(m["full_band"]["y_max"], cfg["filters"]["position"]["horizon_y"])

    def test_band_frame_size_mismatch_raises(self):
        cfg = cfg_synthetic()
        cfg["hiz_30_candidates"]["mser"].update(scale=0.5, full_band=dict(self.BAND, frame_size=[1280, 720]))
        with self.assertRaises(FrameSizeError):
            generate_candidates(canvas(), cfg)


class TestCandidateReduction(unittest.TestCase):
    """Aday azaltma anahtarları (h-j): sign_color açık, diğerleri kapalı; açıkken ölçülen kural gibi çalışıyor mu?
    Ölçülen ve val'de kontrol edilen birleşimler: 1) dedupe_larger + sign_color, 2) 1 + containment,
    3) dedupe_larger tek başına. Gerçek karelerde ölçümle birebir aynılık: measure_filters.py verify-options."""

    COMBOS = {"1": ("dedupe_larger", "sign_color"),
              "2": ("dedupe_larger", "sign_color", "containment"),
              "3": ("dedupe_larger",)}

    @staticmethod
    def cfg(*enabled):
        cfg = cfg_synthetic()
        for k in enabled:
            cfg["filters"][k]["enabled"] = True
        return cfg

    def test_keys_exist_and_defaults(self):
        """Uçtan uca seçim (14 Aralık, val 6 koşul): beyazlık doğruluğu değiştirmeden 6 ms kazandırdı,
        varsayılan açık (min_ratio 0,005). Büyük kutu ve iç içe kutu levha kaybettirdi, kapalı kalıyor."""
        f = load_config()["filters"]
        for k in ("dedupe_larger", "sign_color", "containment"):
            self.assertIn(k, f)
        self.assertTrue(f["sign_color"]["enabled"])
        self.assertEqual(f["sign_color"]["min_ratio"], 0.005)
        self.assertFalse(f["dedupe_larger"]["enabled"])
        self.assertFalse(f["containment"]["enabled"])

    def test_dedupe_larger_keeps_larger(self):
        # IoU 1600 / 1764 = 0,907 >= 0,9: bugünkü kural ilkini (küçük), yeni kural büyüğü tutar
        boxes = [[10, 10, 50, 50], [10, 10, 52, 52]]
        self.assertEqual(dedupe_mask(boxes, 0.9).tolist(), [True, False])
        self.assertEqual(dedupe_larger_mask(boxes, 0.9).tolist(), [False, True])
        self.assertEqual(dedupe_larger_mask(boxes, 0.95).tolist(), [True, True])     # eşiğin altında: ikisi de kalır

    def test_dedupe_frame_switch(self):
        boxes = np.array([[10, 10, 50, 50], [10, 10, 52, 52]])
        gids, keep = np.array([2, 2]), np.array([True, True])
        f_off = self.cfg()["filters"]
        f_on = self.cfg("dedupe_larger")["filters"]
        self.assertEqual(dedupe_frame(gids, boxes, keep, f_off).tolist(), [True, True])    # 0,97: tekrar değil
        self.assertEqual(dedupe_frame(gids, boxes, keep, f_on).tolist(), [False, True])

    def test_containment(self):
        # iç alan / dış alan: 0,64 >= 0,5 -> içteki atılır; 0,04 < 0,5 -> kalır; başka gruptaki kutuya bakılmaz
        boxes = np.array([[0, 0, 100, 100], [10, 10, 90, 90], [40, 40, 60, 60], [10, 10, 90, 90]])
        gids = np.array([2, 2, 2, 0])
        rm = containment_mask(boxes, gids, np.ones(4, bool), 0.5)
        self.assertEqual(rm.tolist(), [False, True, False, False])
        rm = containment_mask(boxes, gids, np.array([False, True, True, True]), 0.5)    # dış kutu zaten atılmış
        self.assertEqual(rm.tolist(), [False, False, False, False])

    def test_sign_color_ratio(self):
        img = canvas(200, 100)
        img[:, :] = (60, 60, 60)                               # koyu gri: V 60 < 90, levha rengi değil
        img[:, 100:150] = WHITE                                # beyaz
        img[:, 150:] = RED                                     # kırmızı
        cfg = self.cfg("sign_color")
        color = (sign_color_table(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cfg), (0, 0))
        r = sign_color_ratio(color, [[10, 10, 50, 50], [110, 10, 140, 50], [160, 10, 190, 50], [80, 10, 120, 50]])
        np.testing.assert_allclose(r, [0.0, 1.0, 1.0, 0.5])
        # offset: kutular tam kare koordinatında, tablo ROI'nin (ör. üstten 20 px kırpılmış) koordinatında
        color2 = (color[0], (0, 20))
        np.testing.assert_allclose(sign_color_ratio(color2, [[110, 30, 140, 70]]), [1.0])

    def test_sign_color_only_listed_groups(self):
        img = canvas(320, 240)
        img[:, :] = (60, 60, 60)
        img[:, 200:] = WHITE
        cfg = self.cfg("sign_color")
        color = (sign_color_table(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cfg), (0, 0))
        groups = {"red": {"boxes": [[20, 20, 80, 80]], "areas": [3600]},            # gri üstünde ama kırmızı grup
                  "blue": {"boxes": [], "areas": []},
                  "hiz_30": {"boxes": [[20, 100, 80, 200], [220, 100, 280, 200]], "areas": [6000, 6000]}}
        out = apply_filters(groups, cfg, img.shape, color)
        self.assertEqual(out, [[20, 20, 80, 80], [220, 100, 280, 200]])          # gri 30 adayı atıldı
        with self.assertRaises(ValueError):
            apply_filters(groups, cfg, img.shape)                                   # tablo verilmeden açık olamaz

    def test_combos_run_and_parallel_same(self):
        img = TestParallel.scene()
        self.assertTrue(detect(img, self.cfg()))                   # boş karşılaştırma olmasın
        for name, keys in self.COMBOS.items():
            with self.subTest(birlesim=name):
                seri, paralel = self.cfg(*keys), self.cfg(*keys)
                seri["parallel"], paralel["parallel"] = False, True
                a, b = detect(img, seri), detect(img, paralel)
                self.assertEqual(a, b)
                self.assertTrue(set(map(tuple, a)) <= set(map(tuple, detect_unfiltered(img, seri))))   # sadece atar


if __name__ == "__main__":
    unittest.main()
