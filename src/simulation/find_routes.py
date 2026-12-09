"""
Faz 1 - Adım 4b: Belirli bir levha sınıfını görmek için iyi başlangıç noktalarını bulur.

Bir başlangıç noktası, hedef levha
  - belli bir mesafe aralığındaysa (ör. 20-120 m),
  - aracın baktığı yöndeyse (önündeyse),
  - ön yüzü araca dönükse
aday sayılır. Bu bir kuş uçuşu tahminidir: yol dönebilir, otomatik pilot kavşakta
başka yöne sapabilir. Adayı --goto ile görüp collect --draw ile doğrula.

Kullanım:
  .\run routes --cls dur
  .\run routes --cls yaya_gecidi --top 15
  .\run routes --map Town07 --cls dur
"""
import argparse

import carla
import numpy as np

from src.simulation.signs import CLASSES, FRONT_SIGN, get_signs
from src.simulation.visibility import facing


def signs_ahead(sp, signs, min_dist, max_dist):
    """
    Başlangıç noktası sp'nin önünde, mesafe aralığındaki levhalar.
    Döner: [(mesafe, cos, levha), ...]  en yakından uzağa sıralı.
    cos > 0.3 ise levhanın ön yüzü araca dönük.
    """
    fv = sp.get_forward_vector()
    fwd = np.array([fv.x, fv.y])
    fwd = fwd / np.linalg.norm(fwd)                 # aracın baktığı yön (yatay, birim)

    seen = []
    for s in signs:
        loc = s["bbox"].location
        v = np.array([loc.x - sp.location.x, loc.y - sp.location.y])
        dist = np.linalg.norm(v)
        if not (min_dist <= dist <= max_dist):
            continue
        if fwd @ (v / dist) < 0.7:                  # cos(45°) ≈ 0.7: önünde değil
            continue
        cos_a = facing(s["bbox"], sp.location, FRONT_SIGN[s["cls"]])
        seen.append((dist, cos_a, s))
    seen.sort(key=lambda x: x[0])
    return seen


def main(argv=None):
    parser = argparse.ArgumentParser(description="Levha sınıfı için başlangıç noktası arar")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town15")
    parser.add_argument("--cls", required=True, choices=list(CLASSES.values()),
                        help="Aranacak levha sınıfı")
    parser.add_argument("--min-dist", type=float, default=20.0,
                        help="Levhaya en az bu kadar uzaktan başla (m)")
    parser.add_argument("--max-dist", type=float, default=120.0,
                        help="Bundan uzaktaki levhaları sayma (m)")
    parser.add_argument("--top", type=int, default=10, help="Kaç aday gösterilsin")
    args = parser.parse_args(argv)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if not world.get_map().name.endswith(args.map):
        print(f"{args.map} yükleniyor...")
        world = client.load_world(args.map)

    cls_id = next(k for k, v in CLASSES.items() if v == args.cls)
    targets = [s for s in get_signs(world) if s["cls"] == cls_id]
    spawns = world.get_map().get_spawn_points()   # collect --spawn ile aynı sıra
    print(f"{args.map}: {len(targets)} '{args.cls}' levhası, {len(spawns)} başlangıç noktası taranıyor")

    candidates = []
    for i, sp in enumerate(spawns):
        seen = signs_ahead(sp, targets, args.min_dist, args.max_dist)
        n_front = sum(1 for _, c, _ in seen if c > 0.3)   # ön yüzü dönük olanlar
        if seen:
            candidates.append((n_front, len(seen), i, seen))

    # Önce ön yüzü görünen levha sayısına, sonra toplam sayıya göre sırala
    candidates.sort(key=lambda c: (-c[0], -c[1]))

    if not candidates:
        print("Hiç aday bulunamadı. --max-dist değerini artırmayı dene.")
        return
    print(f"\nEn iyi {min(args.top, len(candidates))} aday:")
    for n_front, n_all, i, seen in candidates[:args.top]:
        dist, cos_a, s = seen[0]                      # en yakın levha
        print(f"  spawn {i:4d} | önden: {n_front}  toplam: {n_all} | "
              f"en yakın: {dist:5.1f} m, cos {cos_a:+.2f}  {s['key']}")

    print(f"\nKontrol için:  .\\run map --map {args.map} --goto <spawn>")
    print(f"Doğrulamak için: .\\run collect --map {args.map} --spawn <spawn> --frames 40 --draw")


if __name__ == "__main__":
    main()