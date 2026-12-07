# Big-Bang

CARLA 0.9.16 simülatöründe klasik görüntü işleme ve makine öğrenmesiyle trafik levhası tespit ve tanıma.

## Gereksinimler
- CARLA 0.9.16 sunucusu (CarlaUE4.exe)
- **Python 3.12** — `carla==0.9.16` paketi yalnızca bu sürüm için var (3.13+ çalışmaz)

## Kurulum (Windows)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma
1. `CarlaUE4.exe`'yi başlat, harita yüklenene kadar bekle.
2. Proje kök klasöründen bir komut çalıştır (venv'i aktif etmeye gerek yok, `run.bat` doğru Python'u kullanır):
   - `.\run` → komut listesini gösterir
   - `.\run map --map Town10HD` → harita görüntüleyici
   - `.\run weather` → hava durumu test aracı
   - `.\run signs --all` → levha envanteri


## Dökümantasyon
- [Project Onboarding](docs/Onboarding.md)
- [Project Overview](docs/Project_Overview.md)
- [Project Structure](docs/Project_Structure.md)
- [Dataset Classes](docs/Dataset_Classes.md)
- [Dataset Plan](docs/Dataset_Plan.md)
- [Feature Extraction Methods](docs/Feature_Extraction_Methods.md)