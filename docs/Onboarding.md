# Onboarding: Projeyi Sıfırdan Çalıştırmak

Bu rehber, projeyi bilgisayarına ilk kez kuracak ekip üyeleri içindir.
Her adımın sonunda **✅ Kontrol** var: orada yazanı görmeden bir sonraki adıma geçme.
Takılırsan sondaki **Sık karşılaşılan hatalar** bölümüne bak, yine çözülmezse gruba hata mesajının ekran görüntüsünü at.

Toplam süre: CARLA indirmesi hariç yaklaşık 30 dakika.

---

## Adım 1: Python 3.12'yi kur

CARLA'nın Python paketi (`carla==0.9.16`) **yalnızca Python 3.12** ile çalışır. Bilgisayarında başka bir sürüm (ör. 3.13) olabilir, sorun değil, ikisi yan yana durabilir.

1. [python.org/downloads](https://www.python.org/downloads/) adresinden **Python 3.12.x** Windows yükleyicisini indir.
2. Kurulumda varsayılan ayarlarla devam et ("py launcher" seçeneği işaretli kalsın).

**✅ Kontrol:** PowerShell aç ve şunu yaz:
```powershell
py -0
```
Listede `3.12` görünmeli.

---

## Adım 2: CARLA 0.9.16'yı kur

1. [CARLA GitHub Releases](https://github.com/carla-simulator/carla/releases) sayfasında **0.9.16** sürümünü bul.
2. İki dosyayı indir:
   - `CARLA_0.9.16.zip` (simülatörün kendisi)
   - `AdditionalMaps_0.9.16.zip` (ek haritalar; Town07 ve Town15 için gerekli)
3. `CARLA_0.9.16.zip`'i kısa bir yola çıkar, ör. `C:\CARLA_0.9.16`.
4. `AdditionalMaps_0.9.16.zip`'in içeriğini **aynı klasörün içine** (`CarlaUE4.exe` ile aynı yere) çıkar. Üzerine yazmak isterse "Evet" de.

**✅ Kontrol:** `CarlaUE4.exe`'ye çift tıkla. Birkaç dakika içinde bir şehir görüntüsü açılmalı. Fare ve W/A/S/D ile gezebilirsin. Açık kalsın.

---

## Adım 3: Repoyu bilgisayarına çek

Git kurulu değilse önce [git-scm.com](https://git-scm.com/) adresinden kur.

Projeyi koymak istediğin klasörde PowerShell aç ve şunları yaz:
```powershell
git clone https://github.com/Yrdalperen/Big-Bang.git
cd Big-Bang
git switch develop
```

`develop` ekibin ortak çalışma hattıdır. Güncel kod oradadır.

**✅ Kontrol:**
```powershell
git branch --show-current
```
Çıktı `develop` olmalı. Klasörde `run.bat`, `main.py` ve `src/` görünmeli.

---

## Adım 4: Sanal ortamı (venv) kur

Sanal ortam, projeye özel ve izole bir Python kopyasıdır. Projenin paketleri (carla, numpy, opencv) bilgisayarının genel Python'una değil, buraya kurulur. `.venv` klasörü git'e gönderilmez, herkes kendi bilgisayarında kurar.

Proje klasöründeyken:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Venv'i "aktif etmene" gerek yok: komutu `.venv` içindeki Python'u doğrudan çağırarak çalıştırıyoruz.

**✅ Kontrol:**
```powershell
.venv\Scripts\python.exe --version
```
Çıktı `Python 3.12.x` olmalı.

---

## Adım 5: Projeyi çalıştır

Projeyi her zaman `run.bat` ile çalıştırırız. O, venv'deki doğru Python'u kendisi kullanır.

CARLA açıkken (Adım 2) proje klasöründe:
```powershell
.\run
```

**✅ Kontrol:** Komut listesi (`map`, `weather`, `signs`) yazdırılmalı.

Sonra:
```powershell
.\run signs --map Town15
```

Harita yüklenmesi bir dakika kadar sürebilir. **✅ Kontrol:** Çıktının "Aktör levhalar" kısmında şunlara benzer satırlar görmelisin:
```
traffic.speed_limit.30   100
traffic.yield             55
traffic.stop               7
```

Bunu görüyorsan kurulum tamam.

---

## Adım 6: Kendi branch'ine geç

Herkes kendi modülünü kendi `feature/...` branch'inde geliştirir:

| Modül | Branch |
|---|---|
| Simülasyon / veri toplama | `feature/simulation` |
| Görüntü işleme / tespit | `feature/image-processing` |
| Özellik çıkarımı | `feature/feature-extraction` |
| Makine öğrenmesi | `feature/machine-learning` |
| Değerlendirme | `feature/evaluation` |
| Entegrasyon | `feature/integration` |

Kendi branch'ine geçip develop'taki güncel kodu al:
```powershell
git switch feature/<senin-modülün>
git merge develop
git push origin feature/<senin-modülün>
```

---

## Okuman gereken dokümanlar

1. [Project Overview](Project_Overview.md): Projenin amacı ve kapsamı.
2. [Project Structure](Project_Structure.md): Hangi klasör ne işe yarar, kod kuralları.
3. [Dataset Classes](Dataset_Classes.md): Hangi levhaları, hangi haritada tanıyacağız.

---

## Günlük git akışı

```powershell
git switch feature/<senin-modülün>   # kendi branch'inde olduğundan emin ol
git merge develop                    # başkalarının yeniliklerini al
# ... kodunu yaz ...
git status                           # neler değişti?
git add <dosyalar>                   # commit'e girecekleri seç
git status                           # doğru dosyalar mı seçildi?
git commit -m "feat: kırmızı HSV maskesi eklendi"
git push origin feature/<senin-modülün>
```

Commit mesajı önekleri: `feat:` yeni özellik, `fix:` düzeltme, `docs:` dokümantasyon.
Kural: **Bir commit = bir mantıklı değişiklik.** Mesaja "ve" yazman gerekiyorsa iki commit yap.

Bir parçan bitince GitHub'da `feature/...` → `develop` yönünde **Pull Request** aç. Biri inceleyip birleştirir.

---

## Terminal türleri

Windows'ta üç terminal var. Satırın başına bakarak hangisinde olduğunu anla:

| Satır başı | Terminal | Projeyi çalıştırma |
|---|---|---|
| `PS C:\...>` | PowerShell (VS Code varsayılanı) | `.\run signs` |
| `C:\...>` | CMD | `run signs` |
| `$` (ve `MINGW64`/`UCRT64`) | Git Bash | `./run.bat signs` |

Git komutları üçünde de aynıdır.

---

## Sık karşılaşılan hatalar

| Hata mesajı | Sebep | Çözüm |
|---|---|---|
| `ModuleNotFoundError: No module named 'carla'` | Yanlış Python (ör. 3.13) çalışıyor | `python main.py` yerine `.\run` kullan |
| `... cannot be loaded because running scripts is disabled` | PowerShell script yasağı (venv'i `Activate.ps1` ile aktif etmeye çalışınca) | `.\run` kullan; aktif etmek şartsa bir kerelik: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `'Set-ExecutionPolicy' is not recognized` | CMD'desin, bu bir PowerShell komutu | PowerShell aç |
| `.\run : The term '.\run' is not recognized` | Proje klasöründe değilsin | `cd` ile proje klasörüne git |
| `RuntimeError: time-out of ...ms while waiting for the simulator` | CARLA açık değil ya da harita hâlâ yükleniyor | `CarlaUE4.exe`'yi aç, şehir görünene kadar bekle |
| `.\run signs --map Town15` bulunamadı / atlandı | Ek haritalar kurulmamış | Adım 2.4'ü tekrar yap |
| `fatal: pathspec '...' did not match any files` | Dosya adında yazım hatası | Adın ilk harflerini yazıp **Tab** ile tamamla |
| `warning: LF will be replaced by CRLF` | Satır sonu biçimi bilgilendirmesi | Hata değil, yok say |
