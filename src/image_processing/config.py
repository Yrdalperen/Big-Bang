"""Görüntü işleme ayarlarını okur: experiments/configs/image_processing.json

Kodda sabit sayı tutulmaz (docs/Project_Structure.md, kural 5). Bütün eşikler ve yöntem
ayarları bu dosyadan gelir. Değerlerin neden seçildiği:
experiments/configs/image_processing_rationale.md
"""
import json
from functools import lru_cache
from pathlib import Path

CONFIG_FILE = Path(__file__).resolve().parents[2] / "experiments" / "configs" / "image_processing.json"


@lru_cache(maxsize=None)
def load_config(path=CONFIG_FILE):
    """Ayar dosyasını bir kez okur, sonraki çağrılarda aynı sözlüğü döndürür.
    Dönen sözlük paylaşılır: üzerinde değişiklik yapmayın (kopyalayıp değiştirin)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
