"""
3D dünya noktalarını kamera görüntüsündeki piksellere çevirir (izdüşüm).

Adımlar:
  1) Dünya -> kamera:   kameranın ters dönüşüm matrisiyle çarp
  2) Eksen değişimi:    UE (x ileri, y sağ, z yukarı) -> görüntü (x sağ, y aşağı, z ileri)
  3) Perspektif:        u = f*x/z + w/2 ,  v = f*y/z + h/2
"""
import numpy as np
import carla


def build_K(width, height, fov_deg):
    """Kamera iç parametre matrisi (K). f = odak uzaklığı (piksel)."""
    f = width / (2.0 * np.tan(np.radians(fov_deg) / 2.0))
    return np.array([[f, 0, width / 2.0],
                     [0, f, height / 2.0],
                     [0, 0, 1.0]])


def world_to_camera(points_world, w2c):
    """(N,3) dünya noktaları -> (N,3) kamera noktaları (x sağ, y aşağı, z ileri)."""
    pts = np.c_[points_world, np.ones(len(points_world))]   # (N,4): sona 1 ekle
    cam = (w2c @ pts.T)[:3]                                  # UE eksenleri: x ileri, y sağ, z yukarı
    return np.stack([cam[1], -cam[2], cam[0]], axis=1)       # eksen değişimi


def project(points_cam, K):
    """(N,3) kamera noktaları -> (N,2) piksel koordinatları."""
    uvw = (K @ points_cam.T).T      # [f*x + cx*z, f*y + cy*z, z]
    return uvw[:, :2] / uvw[:, 2:3]  # z'ye böl: perspektif


def bbox_to_2d(bbox, w2c, K, img_w, img_h):
    """
    Dünya koordinatlarındaki 3D kutuyu görüntüdeki 2D kutuya çevirir.
    Döner: (x1, y1, x2, y2) ya da kutu görünmüyorsa None.
    """
    verts = bbox.get_world_vertices(carla.Transform())       # 8 köşe (kutu zaten dünya koordinatında)
    pts = np.array([[v.x, v.y, v.z] for v in verts])
    cam = world_to_camera(pts, w2c)

    if np.any(cam[:, 2] <= 0.1):       # bir köşe bile kameranın arkasındaysa atla (3. adımda iyileşecek)
        return None

    uv = project(cam, K)
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)

    if x2 < 0 or y2 < 0 or x1 >= img_w or y1 >= img_h:     # tamamen ekran dışında
        return None
    # Kısmen dışarıdaysa ekran sınırına kırp
    return (max(0.0, x1), max(0.0, y1), min(img_w - 1.0, x2), min(img_h - 1.0, y2))

def bbox_min_depth(bbox, w2c):
    """Kutunun kameraya en yakın köşesinin derinliği (m), kamera ileri ekseni boyunca."""
    verts = bbox.get_world_vertices(carla.Transform())
    pts = np.array([[v.x, v.y, v.z] for v in verts])
    return float(world_to_camera(pts, w2c)[:, 2].min())