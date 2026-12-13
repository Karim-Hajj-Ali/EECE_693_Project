<#
Runs the jobs listed in a CSV file one after the other on the local GPU (plan of 10-12 Dec,
docs/PLAN.md "Final phase"; rules in docs/TECHNICAL_NOTES.md Sections 30-31).

    powershell -ExecutionPolicy Bypass -File scripts\run_phase.ps1 -Jobs scripts\jobs\phase1.csv `
        -Python .venv\Scripts\python.exe -Data ..\xbd_work

CSV columns (';'-separated): name;model;setting;seed;shards;epochs;extra
  setting : michael (test hurricane-michael) or fires (test santa-rosa-wildfire + socal-fire)
  shards  : folder name under -Data (crops64, crops96)
  extra   : further train.py arguments, space-separated; {DATA} is replaced by -Data
Every job also gets: --upsample 128 --batch-size 64 --workers 0 --resume.

Crashes: this PC has random hard crashes of python.exe (0xC0000005 / 0xC0000409, mostly in the
first seconds, once in torchvision's import). Each job gets up to 3 attempts in a row, 20 s apart,
each continuing from the last finished epoch (--resume). Jobs still unfinished after the first pass
get one more pass of 3 attempts at the end. Every attempt is logged in queue_<csv name>.log.
A job whose context file is missing is skipped, not failed, and runs when the queue is started again.
#>
param(
    [Parameter(Mandatory)][string]$Jobs,
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$Data = "..\xbd_work",
    [string]$Runs = ""
)
$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "src"
$env:TQDM_DISABLE = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONFAULTHANDLER = "1"
# fewer CPU threads (10 Dec 23:05): the PC's crashes (illegal-instruction blue screens, python.exe
# access violations) point to CPU instability under load; the GPU does the heavy work anyway
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"
$Python = (Resolve-Path $Python).Path
Add-Type -Namespace XbdPhase -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[XbdPhase.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

$Data = (Resolve-Path $Data).Path
if (-not $Runs) { $Runs = Join-Path $Data "runs" }
New-Item -ItemType Directory -Force $Runs | Out-Null
$tests = @{ michael = @("hurricane-michael"); fires = @("santa-rosa-wildfire", "socal-fire") }
# lines starting with '#' are directives: #repo=<folder> runs the jobs from that checkout (its src\)
$RepoDir = (Get-Location).Path
$raw = Get-Content $Jobs
$Require = $null
foreach ($d in ($raw | Where-Object { $_ -like "#*" })) {
    if ($d -match "^#repo=(.+)$") { $RepoDir = $Matches[1].Trim() }
    if ($d -match "^#require=(.+)$") { $Require = $Matches[1].Trim() }   # e.g. a tests-passed marker
}
$list = ($raw | Where-Object { $_ -notlike "#*" -and $_.Trim() }) | ConvertFrom-Csv -Delimiter ";"
if ($Require -and -not (Test-Path $Require)) {
    "[$(Get-Date -Format s)] list $Jobs NOT run: $Require missing" | Add-Content (Join-Path $Runs "queue_skipped.log")
    exit 0
}
Set-Location $RepoDir
$status = Join-Path $Runs ("queue_" + [IO.Path]::GetFileNameWithoutExtension($Jobs) + ".log")
function Log($msg) { "[$(Get-Date -Format s)] $msg" | Add-Content $status; Write-Host $msg }
$me = Get-Process -Id $PID
Log "queue '$Jobs' started, $($list.Count) jobs, pid $PID, code from $RepoDir"

function Claimed-By-Other($out) {
    # claim.txt = "<pid> <process start time ticks>": a reused pid (another program) does not count
    $c = Join-Path $out "claim.txt"
    if (-not (Test-Path $c)) { return $false }
    $parts = (Get-Content $c -Raw).Trim() -split " "
    if ($parts.Count -lt 2 -or [int]$parts[0] -eq $PID) { return $false }
    $p = Get-Process -Id ([int]$parts[0]) -ErrorAction SilentlyContinue
    return ($p -and $p.StartTime.Ticks -eq [long]$parts[1])
}

function Valid-Result($out) {
    # a blue screen can leave results.json full of zero bytes: such a run is moved away and redone
    $f = Join-Path $out "results.json"
    if (-not (Test-Path $f)) { return $false }
    try { $r = Get-Content $f -Raw | ConvertFrom-Json; if ($null -ne $r.test.macro_f1) { return $true } } catch {}
    $dst = Join-Path $Runs ("_failed\" + $j.name + "_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    Move-Item $out $dst
    Log "moved $($j.name) to $dst (results.json unreadable), running it again"
    return $false
}

function Run-Job($j, $pass) {
    $out = Join-Path $Runs $j.name
    if (Valid-Result $out) { Log "skip  $($j.name) (already done)"; return $true }
    if (Claimed-By-Other $out) { Log "skip  $($j.name) (another queue is running it)"; return $true }
    $extra = @()
    if ($j.extra) { $extra = ($j.extra -replace "\{DATA\}", $Data).Split(" ", [StringSplitOptions]::RemoveEmptyEntries) }
    $ci = [array]::IndexOf($extra, "--context")
    if ($ci -ge 0 -and -not (Test-Path $extra[$ci + 1])) { Log "skip  $($j.name) (no context file $($extra[$ci + 1]))"; return $true }
    New-Item -ItemType Directory -Force $out | Out-Null
    "$PID $($me.StartTime.Ticks)" | Set-Content (Join-Path $out "claim.txt")
    $argList = @("-m", "xbd_damage.train", "--shards", (Join-Path $Data $j.shards), "--model", $j.model,
                 "--test-disasters") + $(if ($j.setting -like "test:*") { $j.setting.Substring(5) } else { $tests[$j.setting] }) + @("--epochs", $j.epochs, "--upsample", "128",
                 "--batch-size", "64", "--workers", "0", "--seed", $j.seed, "--out", $out, "--resume") + $extra
    $log = Join-Path $out "stdout.log"
    $t0 = Get-Date
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        if ($attempt -gt 1) { Start-Sleep -Seconds 20 }
        "=== pass $pass attempt $attempt $(Get-Date -Format s)  python $($argList -join ' ')" | Add-Content $log
        $o = Join-Path $out "attempt_out.log"; $e = Join-Path $out "attempt_err.log"
        $p = Start-Process -FilePath $Python -ArgumentList $argList -NoNewWindow -PassThru `
             -RedirectStandardOutput $o -RedirectStandardError $e
        $null = $p.Handle  # keeps the exit code readable
        $res = Join-Path $out "results.json"
        $seen = $null; $lastSize = -1; $lastGrow = Get-Date
        while (-not $p.HasExited) {
            Start-Sleep -Seconds 15
            # finished but python does not exit (seen once on this PC): give it 3 min, then end it
            if (Test-Path $res) {
                if (-not $seen) { $seen = Get-Date }
                elseif (((Get-Date) - $seen).TotalMinutes -gt 3) { Stop-Process -Id $p.Id -Force; Log "ended $($j.name): results written, python hung at exit"; break }
            }
            # no output for 25 min (an epoch takes 0.5-3 min): hung, end it and resume
            $size = (Get-Item $o -ErrorAction SilentlyContinue).Length
            if ($size -ne $lastSize) { $lastSize = $size; $lastGrow = Get-Date }
            elseif (((Get-Date) - $lastGrow).TotalMinutes -gt 25) { Stop-Process -Id $p.Id -Force; Log "ended $($j.name): no output for 25 min"; break }
        }
        $p.WaitForExit(30000) | Out-Null
        $code = $p.ExitCode
        foreach ($f in $o, $e) { if (Test-Path $f) { Get-Content $f | Add-Content $log } }
        if (Test-Path $res) { break }
        Log "crash $($j.name) pass $pass attempt $attempt exit=$code"
    }
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $res = Join-Path $out "results.json"
    if (Test-Path $res) {
        $r = Get-Content $res -Raw | ConvertFrom-Json
        Log ("done  $($j.name)  ${mins} min  test macro-F1=$([math]::Round($r.test.macro_f1, 4))" +
             "  matthew macro-F1=$([math]::Round($r.val.macro_f1, 4))  GPU $([math]::Round($r.gpu_util_mean))%")
        Remove-Item (Join-Path $out "claim.txt") -ErrorAction SilentlyContinue
        return $true
    }
    Log "FAILED $($j.name) after 3 attempts in pass $pass"
    Remove-Item (Join-Path $out "claim.txt") -ErrorAction SilentlyContinue
    return $false
}

$failed = @()
foreach ($j in $list) { if (-not (Run-Job $j 1)) { $failed += $j } }
foreach ($j in $failed) { if (-not (Run-Job $j 2)) { Log "GAVE UP $($j.name) (6 attempts)" } }
Log "queue '$Jobs' finished"
