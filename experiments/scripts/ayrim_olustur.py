"""Ayar (train) / test levha ayrımını üretir -> experiments/configs/levha_ayrimi.json

Kural: docs/Dataset_Kullanim.md, kural 1 -> ayrım kareye göre değil, levhanın key'ine göre;
GroupShuffleSplit, groups=key. Aynı levha hem ayar hem test tarafına düşmez.

Kılavuzda belirtilmeyen, burada seçilen ayarlar:
  - Her sınıf kendi içinde ayrı bölünür (her sınıftan levha iki tarafa da düşsün diye).
  - test_size=0.3, random_state=42

Veri: Temel set (ClearNoon, b0) etiketleri, data/raw altında.
Kullanım (repo kökünden):  python experiments/scripts/ayrim_olustur.py
Gerekli paket: scikit-learn
"""
import json
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

KOK = Path(__file__).resolve().parents[2]
RAW = KOK / "data" / "raw"
CIKTI = KOK / "experiments" / "configs" / "levha_ayrimi.json"
TEST_ORANI = 0.3
RASTGELE = 42

# Temel setteki her levha görünmesi: (sınıf, key)
satirlar = []
for oturum in sorted(RAW.glob("*_ClearNoon_b0_*")):
    for etiket in sorted((oturum / "labels").glob("*.json")):
        for lv in json.loads(etiket.read_text(encoding="utf-8"))["signs"]:
            satirlar.append({"sinif": lv["name"], "key": lv["key"]})

ayar, test = set(), set()
siniflar = sorted({r["sinif"] for r in satirlar})
for sinif in siniflar:
    alt = [r for r in satirlar if r["sinif"] == sinif]
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_ORANI, random_state=RASTGELE)
    i_ayar, i_test = next(gss.split(alt, groups=[r["key"] for r in alt]))
    ayar |= {alt[i]["key"] for i in i_ayar}
    test |= {alt[i]["key"] for i in i_test}
assert not (ayar & test), "Bir levha iki tarafa birden düştü"

ozet = {}
for sinif in siniflar:
    alt = [r for r in satirlar if r["sinif"] == sinif]
    ozet[sinif] = {
        "levha_ayar": len({r["key"] for r in alt if r["key"] in ayar}),
        "levha_test": len({r["key"] for r in alt if r["key"] in test}),
        "gorunme_ayar": sum(r["key"] in ayar for r in alt),
        "gorunme_test": sum(r["key"] in test for r in alt),
    }

cikti = {
    "aciklama": ("Temel set (ClearNoon b0) levhalarının ayar/test ayrımı. Dataset_Kullanim.md kural 1: "
                 "GroupShuffleSplit, groups=key. Her sınıf ayrı, test_size=0.3, random_state=42. "
                 "Üreten: experiments/scripts/ayrim_olustur.py"),
    "ozet": ozet,
    "ayar": sorted(ayar),
    "test": sorted(test),
}
CIKTI.write_text(json.dumps(cikti, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
for sinif, o in ozet.items():
    print(sinif, o)
print(f"toplam levha: ayar {len(ayar)}, test {len(test)} -> {CIKTI.relative_to(KOK)}")
