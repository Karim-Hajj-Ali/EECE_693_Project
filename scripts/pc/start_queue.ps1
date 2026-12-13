# Starts the agreed training queue on this PC (run through START_TRAINING.bat; argument: queue set, default "pc").
#   first : only siamese_mval_michael_s0 (about 10-15 min) - check the setup and get a first F1
#   pc    : everything agreed, in order (mval siamese -> post_only, early -> mask runs -> no-floods seeds)
# Finished runs are skipped and an interrupted run continues from its last epoch, so this can be
# started again at any time. Results (results.json, train_log.csv, summaries) are pushed to the
# matthew-val branch after every run; checkpoints and data stay on this PC.
param([string]$Set = "pc")
$Root = $PSScriptRoot
$repo = Join-Path $Root "EECE_693_Project"
$data = Join-Path $Root "xbd_work"
Set-Location $repo
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
# 96 px crops + masks are ~5.5 GB and PyTorch needs ~3 GB more: below 16 GB, read the crops memory-mapped
$mm = if ($ram -lt 15.5) { Join-Path $Root "mmap_cache" } else { "" }
Write-Host "RAM $ram GB$(if ($mm) { ' -> memory-mapped crops in ' + $mm })"
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set $Set -Python (Join-Path $repo ".venv\Scripts\python.exe") `
    -Shards (Join-Path $data "crops") -CropSize 96 -ShardsBig (Join-Path $data "crops96") -Runs (Join-Path $data "runs") `
    -PushResults -MmapDir $mm
Write-Host "queue '$Set' finished; see $data\runs\queue_$Set.log"
