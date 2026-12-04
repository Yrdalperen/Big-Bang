# Bütün hava/blur setlerini sırayla çeker (temel ClearNoon seti zaten var).
# Kullanım (proje klasöründe):
#   powershell -ExecutionPolicy Bypass -File .\collect_all.ps1
$sets = @(
    @{ weather = "ClearNoon";    blur = 0.45 },   # blur deneyi
    @{ weather = "CloudyNoon";   blur = 0 },
    @{ weather = "WetNoon";      blur = 0 },
    @{ weather = "HardRainNoon"; blur = 0 },
    @{ weather = "ClearSunset";  blur = 0 }
)
$maps = @("Town15", "Town07")
$start = Get-Date

foreach ($set in $sets) {
    foreach ($map in $maps) {
        $spawns = Get-Content "experiments\configs\$($map.ToLower())_spawns.txt"
        $i = 0
        foreach ($s in $spawns) {
            $i++
            Write-Host "[$((Get-Date).ToString('HH:mm'))] $($set.weather) blur=$($set.blur) $map spawn $s ($i/$($spawns.Count))"
            .\run collect --map $map --spawn $s --frames 100 --weather $set.weather --blur $set.blur
        }
    }
}
Write-Host "Bitti. Toplam süre: $((Get-Date) - $start)"