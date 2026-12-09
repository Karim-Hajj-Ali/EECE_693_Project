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

  Validation on a held-out disaster (TECHNICAL_NOTES Section 29). hurricane-matthew is the validation
  disaster for every decision; it is never trained on. The usual 10% val tiles stay out of training
  and are only recorded (--diag-tile-val), never used to choose anything.
  mval           : siamese, then post_only and early; 3 seeds x (michael, fires); 64 px crops (-Shards)
                   runs <model>_mval_<setting>_s<seed>
  mval_mask      : siamese with and without the footprint mask, S px crops (-CropSize / -ShardsBig),
                   3 seeds x (michael, fires): siamese_mval_mask<S>_*, siamese_mval_c<S>_*
  nofloods_seeds : seeds 1 and 2 of the no-floods experiment on the OLD setup (tile validation,
                   matthew in training), post_only and siamese: <model>_michael_nofloods_s<seed>
  pc             : mval, then mval_mask, then nofloods_seeds (the agreed order)
  first          : only siamese_mval_michael_s0 (the first run of "pc"; a quick check of the setup)
  refit          : the final model, only after the choice was made on matthew. Trains -RefitModel on all
                   training disasters INCLUDING matthew for -RefitEpochs epochs and keeps the last one
                   (--select-last), seeds 0, 1, 2, on -RefitSettings (default both). -RefitMask uses the
                   S px mask crops. Runs final_<model>[_mask<S>]_<setting>_s<seed>. Example:
                     run_queue.ps1 -Set refit -RefitModel early -RefitEpochs 6 -RefitSettings michael

  -PushResults   : after every finished run, copy its results.json and train_log.csv to
                   reports\runs\<run>\, refresh the summaries (xbd_damage.val_protocol), commit and push
                   to -Branch. Checkpoints, predictions and data are never committed.
  -CopyResults   : the same copy and summary refresh as -PushResults, but no git at all (commit and push
                   by hand once the team has looked at the results).

Every run uses the same settings as the progress report (10 epochs, 128 px, batch 64, sqrt class
weights, workers 0). A run is skipped when its results.json already exists, so the script can be
stopped and started again without losing anything. Each run writes its console output to
<run dir>\stdout.log, and one line per finished run goes to runs\queue_<set>.log.
#>
param(
    [ValidateSet("seeds", "extras", "multimodal", "backbones", "lodo", "hazard", "mask",
                 "mval", "mval_mask", "nofloods_seeds", "pc", "first", "refit")][string]$Set = "seeds",
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$Shards = "data\crops",
    [int]$CropSize = 128,
    [string]$ShardsBig = "",
    [string]$Runs = "runs",
    # go through the jobs from the end, so a second copy of the same queue can share the work
    [switch]$Reverse,
    [switch]$PushResults,
    [switch]$CopyResults,
    [string]$Branch = "matthew-val",
    # -Set refit only: the model chosen on matthew, its epoch count (median over seeds), which settings
    [string]$RefitModel = "",
    [int]$RefitEpochs = 0,
    [string[]]$RefitSettings = @("michael", "fires"),
    [switch]$RefitMask,
    # memory-map the crops through this folder (machines with less RAM than the crops)
    [string]$MmapDir = ""
)

$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "src"
$env:TQDM_DISABLE = "1"        # keep the log files readable
$env:PYTHONUNBUFFERED = "1"    # so stdout.log fills while a run is going, not only at the end

# keep Windows from sleeping while this queue runs (the request ends with this process; no setting changes)
Add-Type -Namespace XbdQueue -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[XbdQueue.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

$settings = [ordered]@{
    michael = @("hurricane-michael")
    fires   = @("santa-rosa-wildfire", "socal-fire")
}
$floods = @("hurricane-harvey", "hurricane-florence", "midwest-flooding")

function Job($name, $model, $test, $seed, $extra = @(), $shards = $null, $epochs = 10) {
    # $shards: shard folder for this job (default: -Shards)
    [pscustomobject]@{ name = $name; model = $model; test = $test; seed = $seed; extra = $extra; shards = $shards
                       epochs = $epochs }
}

function Copy-Results($name) {
    # results.json + train_log.csv only; never checkpoints, predictions or data
    $src = Join-Path $Runs $name
    $dst = Join-Path "reports\runs" $name
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item (Join-Path $src "results.json"), (Join-Path $src "train_log.csv") $dst -Force
    & $Python -m xbd_damage.val_protocol --runs $Runs --out reports\results\val_protocol *> (Join-Path $Runs "val_protocol.log")
}

function Push-Results($name) {
    Copy-Results $name
    git add -- "reports/runs/$name" "reports/results/val_protocol.md" "reports/results/val_protocol.json" "reports/figures/val_protocol.png" 2>$null
    git commit -q -m "results: $name" 2>$null
    git pull -q --rebase origin $Branch 2>$null
    git push -q origin "HEAD:$Branch" 2>$null
    if ($LASTEXITCODE -ne 0) { "[$(Get-Date -Format s)] push failed for $name (goes with the next push)" | Add-Content $status }
    else { "[$(Get-Date -Format s)] pushed $name to $Branch" | Add-Content $status }
}

$valArgs = @("--val-disasters", "hurricane-matthew", "--diag-tile-val")
$jobs = @()
if ($Set -eq "first") {
    $jobs += Job "siamese_mval_michael_s0" "siamese" $settings["michael"] 0 $valArgs
}
if ($Set -in "mval", "pc") {
    foreach ($m in "siamese", "post_only", "early") {
        foreach ($s in 0, 1, 2) {
            foreach ($k in $settings.Keys) {
                $jobs += Job "${m}_mval_${k}_s$s" $m $settings[$k] $s $valArgs
            }
        }
    }
}
if ($Set -in "mval_mask", "pc") {
    if (-not $ShardsBig) { $ShardsBig = "data\crops$CropSize" }
    if (-not (Test-Path (Join-Path $ShardsBig "*.npz"))) {
        Write-Warning "no shards in $ShardsBig (needs crops.py --size $CropSize --mask): mask runs left out"
    } else {
        foreach ($s in 0, 1, 2) {
            foreach ($k in $settings.Keys) {
                $jobs += Job "siamese_mval_mask${CropSize}_${k}_s$s" "siamese" $settings[$k] $s ($valArgs + @("--mask")) $ShardsBig
                $jobs += Job "siamese_mval_c${CropSize}_${k}_s$s" "siamese" $settings[$k] $s $valArgs $ShardsBig
            }
        }
    }
}
if ($Set -in "nofloods_seeds", "pc") {
    # OLD setup on purpose: tile validation and matthew in training. Without matthew AND the floods,
    # michael's training data has almost no minor damage left, so the result would not be about floods.
    # --loader torch: seed 0 and the reference runs were trained with the old DataLoader, so the
    # training data is the only thing that changes.
    foreach ($s in 1, 2) {
        foreach ($m in "post_only", "siamese") {
            $jobs += Job "${m}_michael_nofloods_s$s" $m $settings["michael"] $s (@("--loader", "torch", "--exclude-train") + $floods)
        }
    }
}
if ($Set -eq "refit") {
    if (-not $RefitModel -or $RefitEpochs -lt 1) {
        Write-Error "-Set refit needs -RefitModel and -RefitEpochs (the epoch count chosen on matthew)"
        exit 1
    }
    $refitShards, $refitExtra, $tag = $null, @("--select-last"), $RefitModel
    if ($RefitMask) {
        if (-not $ShardsBig) { $ShardsBig = "data\crops$CropSize" }
        $refitShards, $refitExtra, $tag = $ShardsBig, @("--select-last", "--mask"), "${RefitModel}_mask$CropSize"
    }
    # no --val-disasters: matthew goes back into training. The usual 10% val tiles stay out, as in the
    # matthew runs, so adding matthew is the only change; they are only logged (--select-last).
    foreach ($s in 0, 1, 2) {
        foreach ($k in $RefitSettings) {
            $jobs += Job "final_${tag}_${k}_s$s" $RefitModel $settings[$k] $s $refitExtra $refitShards $RefitEpochs
        }
    }
}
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
                 "--test-disasters") + $j.test + @("--epochs", "$($j.epochs)", "--upsample", "128", "--batch-size", "64",
                 "--workers", "0", "--seed", "$($j.seed)", "--out", $out, "--resume") + $j.extra
    if ($MmapDir) { $argList += @("--mmap-dir", $MmapDir) }
    $t0 = Get-Date
    & $Python @argList *> (Join-Path $out "stdout.log")
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $line = "[$(Get-Date -Format s)] done  $($j.name)  exit=$code  ${mins} min"
    $res = Join-Path $out "results.json"
    if (Test-Path $res) {
        $r = Get-Content $res -Raw | ConvertFrom-Json
        $line += "  test macro-F1=$([math]::Round($r.test.macro_f1, 4))  val macro-F1=$([math]::Round($r.best_val_macro_f1, 4))"
        if ($r.gpu_util_mean) { $line += "  GPU $([math]::Round($r.gpu_util_mean))%" }
    }
    $line | Add-Content $status
    Write-Host $line
    if ($PushResults -and (Test-Path $res)) { Push-Results $j.name }
    elseif ($CopyResults -and (Test-Path $res)) { Copy-Results $j.name }
}
"[$(Get-Date -Format s)] queue '$Set' finished" | Add-Content $status
