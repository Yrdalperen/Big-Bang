# Bütün hava/blur setlerini sırayla çeker (temel ClearNoon seti zaten var).
# Kullanım (proje klasöründe, CARLA açıkken):
#   powershell -ExecutionPolicy Bypass -File .\collect_all.ps1
$sets = @(
    @{ weather = "ClearNoon";    blur = 0.45 },   # blur deneyi
    @{ weather = "CloudyNoon";   blur = 0 },
    @{ weather = "WetNoon";      blur = 0 },
    @{ weather = "HardRainNoon"; blur = 0 },
    @{ weather = "ClearSunset";  blur = 0 }
)
$maps = @("Town15", "Town07")
$RESTART_EVERY = 15     # bu kadar oturumda bir CARLA yeniden başlatılır (VRAM sızıntısı)

# Çalışan CARLA'nın exe yolunu baştan öğren, yeniden başlatırken kullanacağız
$carlaExe = (Get-Process *carla* | Select-Object -First 1).Path
Write-Host "CARLA: $carlaExe"

function Restart-Carla {
    Write-Host "CARLA yeniden başlatılıyor (bellek temizliği)..."
    Get-Process *carla* -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 10
    Start-Process $carlaExe
    # 2000 portu açılana kadar bekle (en fazla 3 dk), sonra yüklenmesi için biraz daha
    for ($t = 0; $t -lt 36; $t++) {
        Start-Sleep -Seconds 5
        if ((Test-NetConnection localhost -Port 2000 -WarningAction SilentlyContinue).TcpTestSucceeded) { break }
    }
    Start-Sleep -Seconds 20
    Write-Host "CARLA hazır."
}

$start = Get-Date
$count = 0
foreach ($set in $sets) {
    foreach ($map in $maps) {
        $spawns = Get-Content "experiments\configs\$($map.ToLower())_spawns.txt"
        $i = 0
        foreach ($s in $spawns) {
            $i++
            # Bu spawn bu sette zaten tamamlandıysa atla (çökme sonrası kaldığı yerden devam)
            $done = Get-ChildItem "data\raw" -Directory -Filter "$($map)_$($set.weather)_b$($set.blur)_*" |
                Where-Object { (Test-Path "$($_.FullName)\meta.json") -and
                               (Get-ChildItem "$($_.FullName)\rgb").Count -ge 100 } |
                Where-Object { (Get-Content "$($_.FullName)\meta.json" | ConvertFrom-Json).spawn -eq [int]$s }
            if ($done) { Write-Host "  atlandı: $map spawn $s zaten var"; continue }

            if ($count -gt 0 -and $count % $RESTART_EVERY -eq 0) { Restart-Carla }
            $count++

            Write-Host "[$((Get-Date).ToString('HH:mm'))] $($set.weather) blur=$($set.blur) $map spawn $s ($i/$($spawns.Count))"
            .\run collect --map $map --spawn $s --frames 100 --weather $set.weather --blur $set.blur
        }
    }
}
Write-Host "Bitti. Toplam süre: $((Get-Date) - $start)"