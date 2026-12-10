<#
Single entry point for the 10-12 Dec runs on this PC. Started by the Startup-folder entry after every
logon (so the queue continues after a reboot / blue screen) and by hand. Safe to start any number of
times: it takes over from an older copy of itself, every finished run is skipped, and an
interrupted run continues from its last finished epoch.

Steps: log the boot / crash events -> fetch data/context_hazard.csv from origin/matthew-val if git
has GitHub credentials -> the remaining old mask runs -> mask check and ResNet-50 probe (once) ->
the CSV job lists in scripts\jobs\order.txt, in order (the order file is read again after every
list, so lists added later run too).
Create <EECE693>\NO_AUTOSTART to stop it from starting at logon.
#>
$ErrorActionPreference = "Continue"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$root = Split-Path -Parent $repo
$data = Join-Path $root "xbd_work"
$py = Join-Path $repo ".venv\Scripts\python.exe"
$log = Join-Path $root "resume.log"
$git = "C:\Program Files\Git\cmd\git.exe"
function L($m) { "[$(Get-Date -Format s)] $m" | Add-Content $log; Write-Host $m }
$host.UI.RawUI.WindowTitle = "EECE693 runs (leave open)"
if ((Test-Path (Join-Path $root "NO_AUTOSTART")) -and $args -contains "-autostart") { L "NO_AUTOSTART present, not starting"; exit }
L "=== resume started (pid $PID) $($args -join ' ')"

# take over from an older copy (and the step*.ps1 launchers of 10 Dec): stop them and their training
$mine = @($PID)
$p = Get-CimInstance Win32_Process -Filter "ProcessId=$PID"; if ($p) { $mine += $p.ParentProcessId }
$old = Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -notin $mine -and $_.CommandLine -and (
    ($_.CommandLine -match "EECE693" -and $_.CommandLine -match "(resume|step\d_\w+|run_phase|run_queue|start_queue)\.ps1") -or
    ($_.Name -eq "python.exe" -and $_.CommandLine -match "xbd_damage\.(train|tta_eval)|probe_backbone|mask_zero_check")) }
foreach ($o in $old) { L "stopping older process $($o.ProcessId) $($o.Name)"; Stop-Process -Id $o.ProcessId -Force -ErrorAction SilentlyContinue }
if ($old) { Start-Sleep -Seconds 5 }
Get-ChildItem (Join-Path $data "runs") -Directory | ForEach-Object {
    if (-not (Test-Path (Join-Path $_.FullName "results.json"))) { Remove-Item (Join-Path $_.FullName "claim.txt") -ErrorAction SilentlyContinue }
}

$os = Get-CimInstance Win32_OperatingSystem
L "last boot $($os.LastBootUpTime)"
Get-WinEvent -FilterHashtable @{LogName='System'; Id=41,1001,6008; StartTime=(Get-Date).AddHours(-12)} -ErrorAction SilentlyContinue |
    Select-Object -First 6 | ForEach-Object { L "event $($_.Id) $($_.TimeCreated): $(($_.Message -replace '\s+', ' ').Substring(0, [Math]::Min(170, ($_.Message -replace '\s+', ' ').Length)))" }

function Fetch-Hazard {
    $dst = Join-Path $data "context_hazard.csv"
    if (Test-Path $dst) { return }
    if (-not (Test-Path $git)) { L "hazard: git not installed"; return }
    $env:GCM_INTERACTIVE = "never"; $env:GIT_TERMINAL_PROMPT = "0"
    $pr = Join-Path $root "push_repo"
    if (-not (Test-Path (Join-Path $pr ".git"))) {
        & $git clone -q --branch matthew-val https://github.com/Karim-Hajj-Ali/EECE_693_Project.git $pr 2>&1 | Out-Null
    } else { & $git -C $pr fetch -q origin 2>&1 | Out-Null }
    if (-not (Test-Path (Join-Path $pr ".git"))) { L "hazard: cannot reach GitHub (no sign-in on this PC yet)"; return }
    $path = & $git -C $pr ls-tree -r --name-only origin/matthew-val 2>$null | Where-Object { $_ -match "(^|/)context_hazard\.csv$" } | Select-Object -First 1
    if (-not $path) { L "hazard: context_hazard.csv not on origin/matthew-val yet"; return }
    $tmp = "$dst.tmp"
    cmd /c "`"$git`" -C `"$pr`" show origin/matthew-val:$path > `"$tmp`""
    if ((Test-Path $tmp) -and (Get-Item $tmp).Length -gt 1000) { Move-Item -Force $tmp $dst; L "hazard: fetched $path ($((Get-Item $dst).Length) bytes)" }
    else { L "hazard: could not extract $path" }
}
Fetch-Hazard

Set-Location $repo
$env:PYTHONPATH = "src"; $env:PYTHONFAULTHANDLER = "1"; $env:TQDM_DISABLE = "1"
$done = @{}
$jobs = Join-Path $repo "scripts\jobs"
while ($true) {
    $next = Get-Content (Join-Path $jobs "order.txt") | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $done[$_] } | Select-Object -First 1
    if (-not $next) { break }
    if ($next -eq "phase1a.csv" -or $next -like "phase2*" ) {
        # once, before the new runs: mask check of the old mask runs and the ResNet-50 probe
        if (-not (Test-Path (Join-Path $data "mask_zero_check.json"))) {
            for ($i = 1; $i -le 3; $i++) { & $py (Join-Path $root "mask_zero_check.py") *> (Join-Path $root "mask_check.log"); if ($LASTEXITCODE -eq 0) { break } }
            L "mask check exit=$LASTEXITCODE"
        }
        if (-not (Test-Path (Join-Path $data "probe_backbone.json"))) {
            for ($i = 1; $i -le 4; $i++) { & $py scripts\pc\probe_backbone.py --out (Join-Path $data "probe_backbone.json") *> (Join-Path $root "probe.log"); if ($LASTEXITCODE -eq 0) { break } }
            L "probe exit=$LASTEXITCODE"
        }
    }
    if ($next -like "*c1*") { Fetch-Hazard }
    L "queue $next"
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_phase.ps1 -Jobs (Join-Path $jobs $next) -Python $py -Data $data
    L "queue $next returned"
    $done[$next] = $true
}
L "=== all job lists in order.txt done"
