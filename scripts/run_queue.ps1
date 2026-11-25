<#
Runs a queue of training jobs one after the other on the local GPU.

Usage (from the project root):
    powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set seeds
    powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set extras

  seeds  : post_only / early / siamese on both held-out settings, seeds 0, 1, 2 (18 runs),
           plus a siamese trained from scratch on each setting (no ImageNet weights).
  extras : label-noise training, the flood-exclusion test, the random-split comparison and a
           learning curve (10 / 25 / 50% of the training tiles).
  multimodal : siamese + GHSL population context (late fusion), 3 seeds per setting, plus the
           rank-feature shortcut check and the hurricane-matthew time-rule check.
           Needs data\context_ghsl.csv (python -m xbd_damage.ghsl features ...).
  backbones : siamese on michael with MobileNetV3, EfficientNet-B0, ResNet-34 and ResNet-50.
  hazard : siamese + terrain / hazard-footprint context (data\context_hazard.csv from xbd_damage.hazard),
           with and without the hazard-type one-hots, 3 seeds per setting.
  lodo   : leave-one-disaster-out, post_only and siamese, every disaster held out on its own
           (michael is skipped, it is the same run as post_only_michael_s0 / siamese_michael_s0).
  mask   : footprint-mask experiment, siamese on both settings, 3 seeds each (S = -CropSize, default 128):
           siamese_mask<S>_*  = S px crops + the building's footprint as a 4th channel (--mask)
           siamese_c<S>_*     = S px crops, no mask (separates "bigger crops" from "mask")
           The reference is the existing siamese_{michael,fires}_s? (64 px, no mask).
           Needs data\crops<S> first (128 px: about 10 GB of RAM when training loads it, 96 px: 5.5 GB):
             python -m xbd_damage.crops --index data\index.csv --out data\crops128 --size 128 --mask
           On Linux / Colab use scripts/run_queue.sh (same jobs and names).

Every run uses the same settings as the progress report (10 epochs, 128 px, batch 64, sqrt class
weights, workers 0). A run is skipped when its results.json already exists, so the script can be
stopped and started again without losing anything. Each run writes its console output to
<run dir>\stdout.log, and one line per finished run goes to runs\queue_<set>.log.
#>
param(
    [ValidateSet("seeds", "extras", "multimodal", "backbones", "lodo", "hazard", "mask")][string]$Set = "seeds",
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$Shards = "data\crops",
    [int]$CropSize = 128,
    [string]$ShardsBig = "",
    [string]$Runs = "runs",
    # go through the jobs from the end, so a second copy of the same queue can share the work
    [switch]$Reverse
)

$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "src"
$env:TQDM_DISABLE = "1"        # keep the log files readable
$env:PYTHONUNBUFFERED = "1"    # so stdout.log fills while a run is going, not only at the end

$settings = [ordered]@{
    michael = @("hurricane-michael")
    fires   = @("santa-rosa-wildfire", "socal-fire")
}
$floods = @("hurricane-harvey", "hurricane-florence", "midwest-flooding")

function Job($name, $model, $test, $seed, $extra = @(), $shards = $null) {
    # $shards: shard folder for this job (default: -Shards)
    [pscustomobject]@{ name = $name; model = $model; test = $test; seed = $seed; extra = $extra; shards = $shards }
}

$jobs = @()
if ($Set -eq "seeds") {
    # seed-major order, so a full set of models exists early even if the night gets cut short
    foreach ($s in 0, 1, 2) {
        foreach ($k in $settings.Keys) {
            foreach ($m in "post_only", "early", "siamese") {
                $jobs += Job "${m}_${k}_s$s" $m $settings[$k] $s
            }
        }
    }
    foreach ($k in $settings.Keys) {
        $jobs += Job "siamese_${k}_scratch_s0" "siamese" $settings[$k] 0 @("--no-pretrained")
    }
}
elseif ($Set -eq "hazard") {
    $ctx = @("--context", "data\context_hazard.csv", "--context-dropout", "0.3")
    foreach ($s in 0, 1, 2) {
        foreach ($k in $settings.Keys) {
            $jobs += Job "siamese_hz_${k}_s$s" "siamese" $settings[$k] $s ($ctx + @("--context-features", "generic"))
            $jobs += Job "siamese_hztype_${k}_s$s" "siamese" $settings[$k] $s ($ctx + @("--context-features", "generic_type"))
        }
    }
}
elseif ($Set -eq "lodo") {
    # the hazard-context runs are the multimodal part of the project, so they go before this long
    # sweep. Finished runs are skipped, so running the hazard set here and again later is harmless.
    if (-not $Reverse) { powershell -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath -Set hazard }
    $all = @("guatemala-volcano", "hurricane-florence", "hurricane-harvey", "hurricane-matthew",
             "mexico-earthquake", "midwest-flooding", "palu-tsunami", "santa-rosa-wildfire", "socal-fire")
    foreach ($m in "post_only", "siamese") {
        foreach ($d in $all) {
            $jobs += Job "${m}_lodo_${d}_s0" $m @($d) 0
        }
    }
}
elseif ($Set -eq "mask") {
    if (-not $ShardsBig) { $ShardsBig = "data\crops$CropSize" }
    if (-not (Test-Path (Join-Path $ShardsBig "*.npz"))) {
        Write-Error "no shards in $ShardsBig - run: python -m xbd_damage.crops --index data\index.csv --out $ShardsBig --size $CropSize --mask"
        exit 1
    }
    # seed-major and mask first, so the main comparison (mask vs the old siamese) exists early
    foreach ($s in 0, 1, 2) {
        foreach ($k in $settings.Keys) {
            $jobs += Job "siamese_mask${CropSize}_${k}_s$s" "siamese" $settings[$k] $s @("--mask") $ShardsBig
        }
        foreach ($k in $settings.Keys) {
            $jobs += Job "siamese_c${CropSize}_${k}_s$s" "siamese" $settings[$k] $s @() $ShardsBig
        }
    }
}
elseif ($Set -eq "backbones") {
    # accuracy vs compute: same siamese design and settings, different ImageNet backbones
    foreach ($b in "mobilenet_v3_large", "efficientnet_b0", "resnet34", "resnet50") {
        $jobs += Job "siamese_${b}_michael_s0" "siamese" $settings["michael"] 0 @("--backbone", $b)
    }
}
elseif ($Set -eq "multimodal") {
    # run B of the multimodal plan: siamese + GHSL population context, late fusion, modality dropout 0.3
    $ctx = @("--context", "data\context_ghsl.csv", "--context-dropout", "0.3")
    foreach ($s in 0, 1, 2) {
        foreach ($k in $settings.Keys) {
            $jobs += Job "siamese_ctx_${k}_s$s" "siamese" $settings[$k] $s ($ctx + @("--context-features", "log"))
        }
    }
    # shortcut check: same model, but each feature is a percentile inside its own disaster
    # (seeds 1 and 2 were added after seed 0 on michael came out surprisingly high)
    foreach ($s in 0, 1, 2) {
        foreach ($k in $settings.Keys) {
            $jobs += Job "siamese_ctxrank_${k}_s$s" "siamese" $settings[$k] $s ($ctx + @("--context-features", "rank"))
        }
    }
    # time-rule check: hurricane-matthew (Oct 2016) treated as having no context
    $jobs += Job "siamese_ctx_michael_maskmatthew_s0" "siamese" $settings["michael"] 0 ($ctx + @("--context-features", "log", "--context-mask", "hurricane-matthew"))
}
else {
    # label noise: flip a fraction of training labels to a neighbouring damage level
    # 3 seeds per noise level (seed 0 first, so one full curve exists early)
    foreach ($s in 0, 1, 2) {
        foreach ($p in 0.1, 0.2, 0.4) {
            $tag = [int]($p * 100)
            $jobs += Job "siamese_michael_noise${tag}_s$s" "siamese" $settings["michael"] $s @("--label-noise", "$p")
        }
    }
    # flood hypothesis: does major damage on michael improve without the flood disasters in training?
    foreach ($m in "post_only", "siamese") {
        $jobs += Job "${m}_michael_nofloods_s0" $m $settings["michael"] 0 (@("--exclude-train") + $floods)
    }
    # random tile split over all disasters (what most papers do) to show how optimistic it is
    foreach ($m in "post_only", "siamese") {
        $jobs += Job "${m}_randomsplit_s0" $m @("none") 0 @("--random-split", "0.12")
    }
    # learning curve: how much does more training data help on an unseen disaster?
    foreach ($f in 0.1, 0.25, 0.5) {
        $tag = [int]($f * 100)
        $jobs += Job "siamese_michael_frac${tag}_s0" "siamese" $settings["michael"] 0 @("--train-frac", "$f")
    }
}

$status = Join-Path $Runs "queue_$Set.log"
New-Item -ItemType Directory -Force $Runs | Out-Null
"[$(Get-Date -Format s)] queue '$Set' started, $($jobs.Count) jobs" | Add-Content $status

if ($Reverse) { [array]::Reverse($jobs) }
foreach ($j in $jobs) {
    $out = Join-Path $Runs $j.name
    if (Test-Path (Join-Path $out "results.json")) {
        "[$(Get-Date -Format s)] skip  $($j.name) (already done)" | Add-Content $status
        continue
    }
    # claim.txt holds the process id of the queue training this run; if that process is still alive,
    # another copy of the queue is on it, so leave it alone
    $claim = Join-Path $out "claim.txt"
    if ((Test-Path $claim) -and (Get-Process -Id ([int](Get-Content $claim -Raw)) -ErrorAction SilentlyContinue)) {
        "[$(Get-Date -Format s)] skip  $($j.name) (another queue is running it)" | Add-Content $status
        continue
    }
    New-Item -ItemType Directory -Force $out | Out-Null
    "$PID" | Set-Content $claim
    $jobShards = if ($j.shards) { $j.shards } else { $Shards }
    $argList = @("-m", "xbd_damage.train", "--shards", $jobShards, "--model", $j.model,
                 "--test-disasters") + $j.test + @("--epochs", "10", "--upsample", "128", "--batch-size", "64",
                 "--workers", "0", "--seed", "$($j.seed)", "--out", $out, "--resume") + $j.extra
    $t0 = Get-Date
    & $Python @argList *> (Join-Path $out "stdout.log")
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $line = "[$(Get-Date -Format s)] done  $($j.name)  exit=$code  ${mins} min"
    $res = Join-Path $out "results.json"
    if (Test-Path $res) {
        $r = Get-Content $res -Raw | ConvertFrom-Json
        $line += "  test macro-F1=$([math]::Round($r.test.macro_f1, 4))  val macro-F1=$([math]::Round($r.best_val_macro_f1, 4))"
    }
    $line | Add-Content $status
}
"[$(Get-Date -Format s)] queue '$Set' finished" | Add-Content $status
