<#
Bütün hava koşullarıyla yeniden eğitim ve ölçüm (allcond_v2).

Sırayla: negatifler (train, val) -> asıl model -> kapı -> uçtan uca ölçüm.
Bir adım hata verirse durur. Çıktısı zaten olan adımı atlar (-Force ile hepsini yeniden yapar).
Ekrandaki her şey experiments/results/logs/ altına da yazılır.

Kullanım (proje kök klasöründen):
  .\experiments\scripts\run_allcond.ps1
  .\experiments\scripts\run_allcond.ps1 -Force
#>
param([switch]$Force)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"       # τ, ← gibi karakterler dosyaya yazılırken çökmesin

# venv varsa onu kullan (run.bat ile aynı), yoksa sistemdeki python
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

$det = "src.image_processing.detect:detect"
$neg = "experiments/results/negatives"

# Her adım: ad, bittiğinde oluşan dosya (varsa adım atlanır), python argümanları
$steps = @(
    @{ Name = "Negatifler (train)";  Out = "$neg/neg_all_train.csv"
       Args = @("-m", "src.integration.make_negatives", "--detector", $det, "--part", "train", "--per-group", "3", "--tag", "neg_all_train") },
    @{ Name = "Negatifler (val)";    Out = "$neg/neg_all_val.csv"
       Args = @("-m", "src.integration.make_negatives", "--detector", $det, "--part", "val", "--per-group", "3", "--tag", "neg_all_val") },
    @{ Name = "Asıl model (rf_all)"; Out = "experiments/models/rf_all.joblib"
       Args = @("-m", "src.integration.train_model", "--algo", "rf", "--features", "hog", "hsv",
                "--negatives", "$neg/neg_all_train.csv", "--name", "rf_all") },
    @{ Name = "Kapı (rf_gate_all)";  Out = "experiments/models/rf_gate_all.joblib"
       Args = @("-m", "src.integration.train_model", "--algo", "rf", "--features", "hsv",
                "--negatives", "$neg/neg_all_train.csv", "--name", "rf_gate_all") },
    @{ Name = "Uçtan uca ölçüm";     Out = "experiments/results/pipeline/allcond_v2/summary.json"
       Args = @("-m", "src.integration.pipeline", "--model", "rf_all", "--detector", $det, "--step", "5",
                "--gate", "rf_gate_all", "--log-preds", "--tag", "allcond_v2") }
)

$logDir = "experiments/results/logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = "$logDir/allcond_v2_$(Get-Date -Format 'yyyyMMdd_HHmm').log"
$total = [System.Diagnostics.Stopwatch]::StartNew()

for ($i = 0; $i -lt $steps.Count; $i++) {
    $s = $steps[$i]
    $head = "[$($i + 1)/$($steps.Count)] $($s.Name)"
    if (-not $Force -and (Test-Path $s.Out)) {
        Write-Host "$head : zaten var ($($s.Out)), atlanıyor" -ForegroundColor DarkGray
        continue
    }
    Write-Host "`n$head  ($(Get-Date -Format 'HH:mm'))" -ForegroundColor Cyan
    "`n===== $head =====" | Out-File -Append -Encoding utf8 $log

    $t = [System.Diagnostics.Stopwatch]::StartNew()
        # Her satırı hem ekrana bas hem de kayda UTF-8 olarak ekle (Tee-Object UTF-16 yazıyordu)
    & $py @($s.Args) 2>&1 | ForEach-Object { $_; "$_" | Out-File -Append -Encoding utf8 $log }
    if ($LASTEXITCODE -ne 0) {                 # Python hata verdiyse sonraki adımlara GEÇME
        Write-Host "`nHATA: '$($s.Name)' başarısız (çıkış kodu $LASTEXITCODE). Ayrıntı: $log" -ForegroundColor Red
        exit 1
    }
    Write-Host ("  bitti: {0:N1} dk" -f $t.Elapsed.TotalMinutes) -ForegroundColor Green
}

Write-Host ("`nHepsi tamam: {0:N1} dk. Kayıt: $log" -f $total.Elapsed.TotalMinutes) -ForegroundColor Green
Write-Host "Eşik analizi için: $py -m src.evaluation.pr_curve allcond_v2"