"""
Faz 1 - Adım 3: Bir levha görüntüde gerçekten görünüyor mu?
Her kontrol bir durum döndürür; --draw modunda renklerle gösterilir.
"""
import numpy as np

OK, BACK, OBLIQUE, SMALL, OCCLUDED = "ok", "arka", "yan", "kucuk", "engel"

# Çizim renkleri (OpenCV BGR sırası)
COLORS = {OK: (0, 255, 0),         # yeşil: etiket alır
          BACK: (0, 0, 255),       # kırmızı: arka yüz
          OBLIQUE: (0, 165, 255),  # turuncu: çok yandan
          SMALL: (0, 255, 255),    # sarı: çok küçük
          OCCLUDED: (255, 0, 0)}   # mavi: önünde engel var


def facing(bbox, cam_loc, front_sign):
    """
    Levhanın kameraya bakma açısının kosinüsü.
    +1: tam karşıdan, 0: tam yandan, negatif: arka yüz.
    front_sign: normalin ön yüzü göstermesi için +1 ya da -1 (sınıfa göre, deneyle bulundu).
    """
    nv = bbox.rotation.get_right_vector()            # plakanın ince ekseni = yüzey normali
    n = np.array([nv.x, nv.y, nv.z]) * front_sign
    d = cam_loc - bbox.location                      # levhadan kameraya
    v = np.array([d.x, d.y, d.z])
    v = v / np.linalg.norm(v)                        # birim vektör yap
    return float(n @ v)                              # iç çarpım = cos(açı)


def check(box, cos_a, min_px, min_cos):
    """Kutunun durumunu döndürür: OK, BACK, OBLIQUE ya da SMALL."""
    if cos_a < 0:
        return BACK
    if cos_a < min_cos:
        return OBLIQUE
    x1, y1, x2, y2 = box
    if min(x2 - x1, y2 - y1) < min_px:   # dar kenarı bile min_px'ten küçükse
        return SMALL
    return OK

def decode_depth(depth_image, height, width):
    """CARLA derinlik görüntüsü -> her pikselin metre cinsinden uzaklığı (H x W dizi)."""
    a = np.frombuffer(depth_image.raw_data, dtype=np.uint8).reshape(height, width, 4).astype(np.float64)
    b, g, r = a[:, :, 0], a[:, :, 1], a[:, :, 2]          # CARLA BGRA sırasıyla verir
    return 1000.0 * (r + g * 256 + b * 65536) / (256 ** 3 - 1)


def occlusion_ratio(depth_m, box, sign_z, tol=0.5):
    """
    Kutudaki piksellerin ne kadarında levhanın ÖNÜNDE bir şey var? (0.0 - 1.0)
    sign_z: plakanın kameraya en yakın köşesinin derinliği (m)
    """
    x1, y1, x2, y2 = map(int, box)
    patch = depth_m[y1:y2 + 1, x1:x2 + 1]       # kutunun içi
    if patch.size == 0:
        return 1.0
    return float(np.mean(patch < sign_z - tol))   # levhadan daha yakın piksellerin oranı