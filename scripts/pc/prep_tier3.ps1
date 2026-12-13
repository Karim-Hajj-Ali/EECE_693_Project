# Tier 3 data experiment (TECHNICAL_NOTES 31.12): check the download, unpack it, build the Tier 3 crops
# with the same code and settings as before, and assemble crops64_full / crops96_full.
# crops64 / crops96 (used by Phase 1-3) are never written to. Safe to run again: finished steps are skipped.
$ErrorActionPreference = "Continue"
$root = "C:\Users\user\Documents\EECE693"
$py   = Join-Path $root "EECE_693_Project\.venv\Scripts\python.exe"
$code = Join-Path $root "EECE_693_Project_B"
$work = Join-Path $root "xbd_work"
$raw  = Join-Path $root "xbd_raw"
$log  = Join-Path $root "prep_tier3.log"
$sha  = "5bf6aaf8a71980b633fb4661776a99a200891de5"
function L($m) { "[$(Get-Date -Format s)] $m" | Add-Content $log }
$env:PYTHONPATH = "src"; $env:CUDA_VISIBLE_DEVICES = ""; $env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"
L "start"

# 1. find and check the archive
$cands = @((Join-Path $root "tier3.tar.gz"), (Join-Path $env:USERPROFILE "Downloads\tier3.tar.gz"))
$tgz = $cands | Where-Object { Test-Path $_ } | Select-Object -First 1
$done = Join-Path $raw "UNPACKED.txt"
if (-not (Test-Path $done)) {
    if (-not $tgz) { L "tier3.tar.gz not found in $($cands -join ' or ')"; exit 1 }
    L "found $tgz ($([math]::Round((Get-Item $tgz).Length/1GB,2)) GB); hashing"
    $h = (Get-FileHash $tgz -Algorithm SHA1).Hash.ToLower()
    if ($h -ne $sha) { L "SHA1 MISMATCH $h (expected $sha). Still downloading or corrupt; stopping."; exit 1 }
    L "SHA1 ok"
    New-Item -ItemType Directory -Force $raw | Out-Null
    New-Item -ItemType Directory -Force (Join-Path $raw "t3") | Out-Null
    $o = & tar -xzf $tgz -C (Join-Path $raw "t3") 2>&1 | Out-String
    L "tar exit $LASTEXITCODE $($o.Trim())"
    if ($LASTEXITCODE -ne 0) { exit 1 }
    "$sha $(Get-Date -Format s)" | Set-Content $done
}
$iroot = if (Test-Path (Join-Path $raw "t3\labels")) { $raw } else { Join-Path $raw "t3" }
L "index root $iroot; folders: $((Get-ChildItem $iroot -Directory).Name -join ', ')"

# 2. index of the Tier 3 buildings (with lon/lat)
Set-Location $code
$idx = Join-Path $work "index_tier3.csv"
if (-not (Test-Path $idx)) {
    $o = & $py -m xbd_damage.index --root $iroot --out $idx 2>&1 | Out-String
    L "index exit $LASTEXITCODE $($o.Trim() -split "`n" | Select-Object -Last 2)"
    if ($LASTEXITCODE -ne 0) { Remove-Item $idx -ErrorAction SilentlyContinue; exit 1 }
}

# 3. leakage asserts + per-disaster summary (classes, lon/lat box)
$chk = @'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
bad = {"hurricane-michael", "hurricane-matthew", "santa-rosa-wildfire", "socal-fire"} & set(d.disaster)
assert not bad, f"Tier 3 contains a test/validation disaster: {bad}"
g = d.groupby("disaster")
s = pd.DataFrame({"n": g.size(), "tiles": g.tile_id.nunique(),
                  "lon_min": g.lon.min(), "lon_max": g.lon.max(), "lat_min": g.lat.min(), "lat_max": g.lat.max()})
s = s.join(pd.crosstab(d.disaster, d.label_id))
print(s.round(3).to_string())
'@
$chkf = Join-Path $work "tier3_check.py"; $chk | Set-Content -Encoding utf8 $chkf
$o = & $py $chkf $idx 2>&1 | Out-String
L "check exit $LASTEXITCODE`n$o"
if ($LASTEXITCODE -ne 0) { exit 1 }

# 4. 96 px crops with masks, one disaster at a time; a shard that does not load is rebuilt
$c96 = Join-Path $work "crops96_t3"; $c64 = Join-Path $work "crops64_t3"
New-Item -ItemType Directory -Force $c96 | Out-Null
$okf = @'
import sys, numpy as np
try:
    d = np.load(sys.argv[1]); n = len(d["y"]); assert d["X"].shape[0] == n and n > 0; print(n)
except Exception as e:
    print("BAD", e); sys.exit(1)
'@
$okp = Join-Path $work "shard_ok.py"; $okf | Set-Content -Encoding utf8 $okp
$dis = (& $py -c "import pandas as pd,sys; print(' '.join(sorted(pd.read_csv(sys.argv[1]).disaster.unique())))" $idx).Trim() -split ' '
foreach ($d in $dis) {
    $f = Join-Path $c96 "$d.npz"
    if (Test-Path $f) { & $py $okp $f | Out-Null; if ($LASTEXITCODE -eq 0) { continue }; Remove-Item $f }
    $o = & $py -m xbd_damage.crops --index $idx --out $c96 --size 96 --mask --context 1.5 --max-per-disaster 10000 --seed 0 --disasters $d 2>&1 | Out-String
    L "crops96 $d exit $LASTEXITCODE $($o.Trim())"
}
# 5. 64 px from 96 px (same script as for the 10 old disasters)
foreach ($f in Get-ChildItem $c64 -Filter *.npz -ErrorAction SilentlyContinue) { & $py $okp $f.FullName | Out-Null; if ($LASTEXITCODE -ne 0) { Remove-Item $f.FullName } }
$o = & $py (Join-Path $code "scripts\pc\derive_crops64.py") --src $c96 --dst $c64 2>&1 | Out-String
L "derive64 exit $LASTEXITCODE $($o.Trim())"

# 6. full folders = the 10 old shards (copied unchanged) + the Tier 3 shards
foreach ($pair in @(@("crops96", $c96, "crops96_full"), @("crops64", $c64, "crops64_full"))) {
    $dst = Join-Path $work $pair[2]; New-Item -ItemType Directory -Force $dst | Out-Null
    foreach ($src in @((Join-Path $work $pair[0]), $pair[1])) {
        foreach ($f in Get-ChildItem $src -Filter *.npz) {
            $t = Join-Path $dst $f.Name
            if ((Test-Path $t) -and ((Get-Item $t).Length -eq $f.Length)) { continue }
            Copy-Item $f.FullName $t -Force
        }
    }
    $bad = @(); $n = 0
    foreach ($f in Get-ChildItem $dst -Filter *.npz) { $r = & $py $okp $f.FullName; if ($LASTEXITCODE -ne 0) { $bad += $f.Name } else { $n += [int]$r } }
    L "$($pair[2]): $((Get-ChildItem $dst -Filter *.npz).Count) shards, $n buildings, bad: $($bad -join ', ')"
}
if ((Get-ChildItem (Join-Path $work "crops64_full") -Filter *.npz).Count -eq 19 -and (Get-ChildItem (Join-Path $work "crops96_full") -Filter *.npz).Count -eq 19) {
    "ready $(Get-Date -Format s)" | Set-Content (Join-Path $work "TIER3_READY.txt"); L "TIER3 READY"
} else { L "not ready: expected 19 shards in each full folder" }
