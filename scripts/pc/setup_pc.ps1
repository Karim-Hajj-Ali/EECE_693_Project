# EECE 693 - one-time setup of a Windows PC with an NVIDIA GPU (run through SETUP.bat).
# Everything lives next to this script:
#   <here>\EECE_693_Project      the repo (cloned, branch matthew-val)
#   <here>\xbd_work\crops        64 px shards      } copy these from the laptop's D:\xbd_work
#   <here>\xbd_work\crops96      96 px mask shards }
#   <here>\xbd_work\runs         training runs (created by the queue)
#   <here>\setup.log             what happened, step by step
# Safe to run again: every step checks whether it is already done.
param([string]$Root = $PSScriptRoot)
$ErrorActionPreference = "Continue"
$log = Join-Path $Root "setup.log"
function Log($m) { $line = "[$(Get-Date -Format s)] $m"; Write-Host $line; Add-Content -Path $log -Value $line }
function Have($c) { [bool](Get-Command $c -ErrorAction SilentlyContinue) }
function Refresh-Path { $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User") }
Log "=== setup on $env:COMPUTERNAME in $Root"

# 1. Git and Python 3.12 (winget; per-user Python, so no admin prompt for it)
if (-not (Have git)) {
    Log "installing Git"
    winget install -e --id Git.Git --accept-source-agreements --accept-package-agreements --silent | Out-Null
    Refresh-Path
}
$pyok = $false
if (Have py) { & py -3.12 --version *> $null; $pyok = ($LASTEXITCODE -eq 0) }
if (-not $pyok) {
    Log "installing Python 3.12"
    winget install -e --id Python.Python.3.12 --scope user --accept-source-agreements --accept-package-agreements --silent | Out-Null
    Refresh-Path
}
Log "git: $(git --version 2>&1) | python: $(py -3.12 --version 2>&1)"

# 2. The repo, branch matthew-val
$repo = Join-Path $Root "EECE_693_Project"
$url = "https://github.com/Karim-Hajj-Ali/EECE_693_Project.git"
$bundle = Join-Path $Root "EECE_693_Project_matthew_val.zip"   # full copy of the branch, used if git cannot clone
if (-not (Test-Path (Join-Path $repo ".git"))) {
    git clone $url $repo 2>&1 | ForEach-Object { Log "  $_" }
}
$gitRepo = Test-Path (Join-Path $repo ".git")
if ($gitRepo) {
    Set-Location $repo
    git fetch origin 2>&1 | Out-Null
    if (git ls-remote --heads origin matthew-val) {
        git checkout -q matthew-val 2>$null
        if ($LASTEXITCODE -ne 0) { git checkout -q -b matthew-val origin/matthew-val }
        git pull -q --rebase origin matthew-val 2>&1 | Out-Null
        Log "repo: on matthew-val from GitHub"
    } else {
        git checkout -q -B matthew-val origin/main
        Log "repo: matthew-val does not exist on GitHub yet, created it from main"
    }
    $update = Join-Path $Root "matthew_val_update.zip"
    if (-not (Test-Path "src\xbd_damage\val_protocol.py") -and (Test-Path $update)) {
        Expand-Archive $update -DestinationPath $repo -Force
        if (-not (git config user.email)) {
            $mail = Read-Host "Email of your GitHub account (for the commit author)"
            $name = Read-Host "Your name"
            git config user.email $mail; git config user.name $name
        }
        git add -A
        git commit -q -m "Validation on hurricane-matthew, diagnostic tile validation, fast GPU batches, PC queue" `
            -m "matthew is the validation disaster for every decision and is never trained on; the usual val tiles are kept out of training and only recorded. Leakage guards in make_datasets. FastBatches (whole batches, augmentation on the GPU), GPU/data-wait logging, memory-mapped crops, --select-last for the final refit, xbd_damage.val_protocol report, queue sets mval / mval_mask / nofloods_seeds / pc with push of results.json after every run. TECHNICAL_NOTES Section 29." `
            -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
        git push -u origin matthew-val 2>&1 | ForEach-Object { Log "  $_" }
        if ($LASTEXITCODE -eq 0) { Log "pushed matthew-val to GitHub" } else { Log "WARNING: push failed (sign in to GitHub in git, then: git push -u origin matthew-val)" }
    }
} elseif (Test-Path $bundle) {
    Log "WARNING: git clone failed (not signed in?), using the bundled copy; results will not be pushed"
    Expand-Archive $bundle -DestinationPath $Root -Force
    Set-Location $repo
} else {
    Log "ERROR: could not get the code (git clone failed and no bundle)"; exit 1
}
Set-Location $repo
if (-not (Test-Path "src\xbd_damage\val_protocol.py")) { Log "ERROR: this code does not have the matthew-val changes"; exit 1 }

# 3. Python environment with CUDA PyTorch
$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { py -3.12 -m venv .venv; Log "created .venv" }
& $py -m pip install -q -U pip 2>&1 | Out-Null
& $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
    foreach ($cu in "cu134", "cu130", "cu128", "cu126") {
        Log "installing PyTorch ($cu)"
        & $py -m pip install -q torch torchvision --index-url "https://download.pytorch.org/whl/$cu" 2>&1 | Out-Null
        & $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { break }
    }
}
& $py -m pip install -q numpy pandas pillow matplotlib scikit-learn tqdm pytest 2>&1 | Out-Null
$info = & $py -c "import torch; p=torch.cuda.get_device_properties(0); print(torch.__version__, '|', p.name, '|', round(p.total_memory/2**30,1), 'GB VRAM')" 2>&1
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
Log "torch $info | RAM $ram GB"
if ($LASTEXITCODE -ne 0) { Log "ERROR: PyTorch cannot use the GPU (update the NVIDIA driver?)"; exit 1 }

# 4. Unit tests (includes the PyTorch tests of the mask channel, the val-disaster split and the fast batches)
$env:PYTHONPATH = "src"
& $py -m pytest -q -p no:cacheprovider *> (Join-Path $Root "tests.log")
$t = $LASTEXITCODE
Log "tests exit=$t ($(Get-Content (Join-Path $Root 'tests.log') -Tail 1))"
if ($t -ne 0) { Log "ERROR: tests failed, see tests.log"; exit 1 }

# 5. Smoke runs on synthetic data (pipeline check; the numbers mean nothing)
$sm = Join-Path $Root "smoke"
$ok = $true
function Step($what, [string[]]$a) {
    & $py @a *> (Join-Path $sm "$what.log")
    if ($LASTEXITCODE -ne 0) { Log "ERROR smoke: $what failed, see smoke\$what.log"; $script:ok = $false } else { Log "smoke ok: $what" }
}
New-Item -ItemType Directory -Force $sm | Out-Null
Step "synth" @("-m", "xbd_damage.synth", "--out", "$sm\synth", "--disasters", "4", "--tiles", "10")
Step "index" @("-m", "xbd_damage.index", "--root", "$sm\synth", "--out", "$sm\index.csv")
Step "crops64" @("-m", "xbd_damage.crops", "--index", "$sm\index.csv", "--out", "$sm\crops", "--size", "64")
Step "crops96" @("-m", "xbd_damage.crops", "--index", "$sm\index.csv", "--out", "$sm\crops96", "--size", "96", "--mask")
$common = @("--no-pretrained", "--epochs", "2", "--max-steps", "5", "--upsample", "128", "--batch-size", "16",
            "--test-disasters", "synth-disaster-d", "--resume")
$mv = @("--val-disasters", "synth-disaster-b", "--diag-tile-val")
Step "train_mval" (@("-m", "xbd_damage.train", "--shards", "$sm\crops", "--model", "siamese", "--out", "$sm\runs\mval") + $common + $mv)
Step "train_mval_mask" (@("-m", "xbd_damage.train", "--shards", "$sm\crops96", "--model", "siamese", "--mask", "--out", "$sm\runs\mval_mask") + $common + $mv)
Step "train_early" (@("-m", "xbd_damage.train", "--shards", "$sm\crops", "--model", "early", "--out", "$sm\runs\early") + $common + $mv)
Step "train_old_setup" (@("-m", "xbd_damage.train", "--shards", "$sm\crops", "--model", "post_only", "--out", "$sm\runs\old", "--exclude-train", "synth-disaster-c") + $common)
Step "train_mmap" (@("-m", "xbd_damage.train", "--shards", "$sm\crops96", "--model", "siamese", "--mask", "--out", "$sm\runs\mmap", "--mmap-dir", "$sm\mmap") + $common + $mv)
if (-not $ok) { exit 1 }

# 6. Real data present?
$data = Join-Path $Root "xbd_work"
foreach ($d in "crops", "crops96") {
    $n = @(Get-ChildItem (Join-Path $data "$d\*.npz") -ErrorAction SilentlyContinue).Count
    Log "data: $d has $n shards (expected 10)"
}
Log "=== setup finished OK. Start training with START_TRAINING.bat"
