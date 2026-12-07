"""
Haritadaki levha plakalarını bulur, sınıflandırır ve plakanın 3D kutusunu verir.
Kurallar: docs/Dataset_Classes.md ve 2a keşfi.
"""
import carla

CLASSES = {1: "dur", 2: "yol_ver", 3: "hiz_30", 4: "yaya_gecidi", 5: "kasis"}
# Yüzey normalinin (right vector) ön yüzü göstermesi için çarpan.
# Başlangıçta hepsi +1; --draw testinde ters çıkan sınıf -1 yapılır.
FRONT_SIGN = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1}

# Tek parça (direk + plaka) modellerde plakanın yüksekliği = genişlik x oran
TOP_CROP = {4: 1.0,     # yaya geçidi: kare
            5: 0.87}    # kasis: eşkenar üçgen (yükseklik ≈ 0.87 x kenar)

def speed_limits(world):
    """Hız levhası aktörlerinin konumu ve değeri: [(Location, 30), (Location, 40), ...]"""
    return [(a.get_location(), int(a.type_id.split(".")[-1]))
            for a in world.get_actors().filter("traffic.speed_limit.*")]


def speed_value(obj, limits, max_dist=2.0):
    """Plakaya yatayda en yakın hız aktörünün değeri (max_dist m içinde); yoksa None."""
    loc = obj.bounding_box.location
    best, best_d = None, max_dist
    for aloc, value in limits:
        d = ((aloc.x - loc.x) ** 2 + (aloc.y - loc.y) ** 2) ** 0.5
        if d < best_d:
            best, best_d = value, d
    return best

def classify(obj, limits):
    """Çevre nesnesinin sınıf numarasını döndürür; bizim sınıflardan değilse None."""
    name = obj.name
    if obj.type == carla.CityObjectLabel.TrafficSigns:   # iki parçalı levhaların plakası
        if name.startswith("BP_Stop"):
            return 1
        if name.startswith("BP_Yield"):
            return 2
        if name.startswith("BP_SpeedLimit"):
            # İsimdeki sayı güvenilmez (Town07: 31, 32... kopya numarası). Değeri aktörden al.
            return 3 if speed_value(obj, limits) == 30 else None
    if name.startswith("SM_Signal_CrossWalk"):
        return 4
    if name.startswith("SM_Signal_BumpAhead"):
        return 5
    return None


def plate_bbox(obj, cls):
    """Plakanın kutusu. Tek parçalı modellerde kutunun sadece üst kısmını alır."""
    bb = obj.bounding_box
    if cls not in TOP_CROP:
        return bb                          # iki parçalı: kutu zaten sadece plaka

    e = bb.extent
    half_h = e.x * TOP_CROP[cls]           # plaka yüksekliğinin yarısı (e.x = genişliğin yarısı)
    top = bb.location.z + e.z              # kutunun en üst noktası
    center = carla.Location(bb.location.x, bb.location.y, top - half_h)
    plate = carla.BoundingBox(center, carla.Vector3D(e.x, e.y, half_h))
    plate.rotation = bb.rotation
    return plate


def get_signs(world):
    """Haritadaki bütün hedef levhalar: [{id, cls, name, key, bbox}, ...]"""
    limits = speed_limits(world)
    signs = []
    for obj in world.get_environment_objects(carla.CityObjectLabel.Any):
        cls = classify(obj,limits)
        if cls is None:
            continue
        loc = obj.bounding_box.location
        # Sabit kimlik: BP_ levhaların adı her harita yüklemesinde değişiyor, konumu değişmiyor
        key = f"{CLASSES[cls]}@{loc.x:.1f},{loc.y:.1f},{loc.z:.1f}"
        signs.append({"id": obj.id, "cls": cls, "name": obj.name, "key": key,
                      "bbox": plate_bbox(obj, cls)})
    return signs