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

Every run uses the same settings as the progress report (10 epochs, 128 px, batch 64, sqrt class
weights, workers 0). A run is skipped when its results.json already exists, so the script can be
stopped and started again without losing anything. Each run writes its console output to
<run dir>\stdout.log, and one line per finished run goes to runs\queue_<set>.log.
#>
param(
    [ValidateSet("seeds", "extras", "multimodal", "backbones")][string]$Set = "seeds",
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$Shards = "data\crops",
    [string]$Runs = "runs"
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

function Job($name, $model, $test, $seed, $extra = @()) {
    [pscustomobject]@{ name = $name; model = $model; test = $test; seed = $seed; extra = $extra }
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
    foreach ($p in 0.1, 0.2, 0.4) {
        $tag = [int]($p * 100)
        $jobs += Job "siamese_michael_noise${tag}_s0" "siamese" $settings["michael"] 0 @("--label-noise", "$p")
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

foreach ($j in $jobs) {
    $out = Join-Path $Runs $j.name
    if (Test-Path (Join-Path $out "results.json")) {
        "[$(Get-Date -Format s)] skip  $($j.name) (already done)" | Add-Content $status
        continue
    }
    New-Item -ItemType Directory -Force $out | Out-Null
    $argList = @("-m", "xbd_damage.train", "--shards", $Shards, "--model", $j.model,
                 "--test-disasters") + $j.test + @("--epochs", "10", "--upsample", "128", "--batch-size", "64",
                 "--workers", "0", "--seed", "$($j.seed)", "--out", $out) + $j.extra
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
