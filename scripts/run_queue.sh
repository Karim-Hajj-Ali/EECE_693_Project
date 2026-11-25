#!/usr/bin/env bash
# Runs a queue of training jobs one after the other (Linux / Colab version of run_queue.ps1).
#
# Usage (from the project root):
#   bash scripts/run_queue.sh --set mask --crop-size 96 --shards-big /content/data/crops96 \
#       --runs /content/drive/MyDrive/eece693/runs --workers 2 --seeds 0
#
# Sets (same jobs and run names as run_queue.ps1):
#   seeds, extras, multimodal, backbones, hazard, lodo   see run_queue.ps1
#   mask   footprint-mask experiment, siamese on both settings:
#            siamese_mask<S>_<setting>_s<seed>  crops of S px + footprint mask channel (--mask)
#            siamese_c<S>_<setting>_s<seed>     crops of S px, no mask
#          S = --crop-size, shards from --shards-big (default data/crops<S>). The reference is the
#          existing siamese_<setting>_s<seed> (64 px, no mask).
#
# Filters, to split a queue over several Colab sessions:
#   --seeds "0 1"           only these seeds              (default: 0 1 2)
#   --settings michael      only these settings           (default: michael fires)
#   --only mask             mask set: only "mask" or only "crop" runs (default: both)
#   --max-hours 3.5         do not START a new run after this many hours (a running one finishes)
#   --reverse               go through the jobs from the end
#   --dry-run               print the jobs and their status, train nothing
#
# A run is skipped when its results.json exists. Every run is started with --resume, so a run that was
# cut off (Colab disconnect) continues from its last finished epoch. Console output of each run goes to
# <run>/stdout.log (appended), and one line per finished run to <runs>/queue_<set>.log.
set -u

SET=seeds
PY=${PYTHON:-python}
SHARDS=data/crops
SHARDS_BIG=""
CROP=128
RUNS=runs
WORKERS=0
SEEDS="0 1 2"
SETTINGS="michael fires"
ONLY=""
MAX_HOURS=0
REVERSE=0
DRY=0
EPOCHS=10

while [ $# -gt 0 ]; do
  case "$1" in
    --set) SET=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    --shards) SHARDS=$2; shift 2 ;;
    --shards-big) SHARDS_BIG=$2; shift 2 ;;
    --crop-size) CROP=$2; shift 2 ;;
    --runs) RUNS=$2; shift 2 ;;
    --workers) WORKERS=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --settings) SETTINGS=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --max-hours) MAX_HOURS=$2; shift 2 ;;
    --epochs) EPOCHS=$2; shift 2 ;;
    --reverse) REVERSE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ -z "$SHARDS_BIG" ] && SHARDS_BIG="data/crops$CROP"
for k in $SETTINGS; do
  case "$k" in michael|fires) ;; *) echo "unknown setting $k (use michael and/or fires)" >&2; exit 2 ;; esac
done
case "$ONLY" in ""|mask|crop) ;; *) echo "--only must be mask or crop" >&2; exit 2 ;; esac

export PYTHONPATH=src
export TQDM_DISABLE=1        # keep the log files readable
export PYTHONUNBUFFERED=1    # so stdout.log fills while a run is going

test_of() {
  case "$1" in
    michael) echo "hurricane-michael" ;;
    fires) echo "santa-rosa-wildfire socal-fire" ;;
    *) echo "unknown setting $1" >&2; exit 2 ;;
  esac
}
FLOODS="hurricane-harvey hurricane-florence midwest-flooding"

# parallel arrays, one entry per job
J_NAME=(); J_MODEL=(); J_TEST=(); J_SEED=(); J_SHARDS=(); J_EXTRA=()
job() {  # job <name> <model> "<test disasters>" <seed> <shards> [extra args...]
  J_NAME+=("$1"); J_MODEL+=("$2"); J_TEST+=("$3"); J_SEED+=("$4"); J_SHARDS+=("$5")
  shift 5
  J_EXTRA+=("$*")
}

case "$SET" in
  mask)
    if ! ls "$SHARDS_BIG"/*.npz >/dev/null 2>&1; then
      echo "no shards in $SHARDS_BIG - build them with:" >&2
      echo "  python -m xbd_damage.crops --index data/index.csv --out $SHARDS_BIG --size $CROP --mask" >&2
      exit 1
    fi
    # seed-major and mask first, so the main comparison exists early
    for s in $SEEDS; do
      for k in $SETTINGS; do
        [ "$ONLY" = "crop" ] || job "siamese_mask${CROP}_${k}_s$s" siamese "$(test_of $k)" "$s" "$SHARDS_BIG" --mask
      done
      for k in $SETTINGS; do
        [ "$ONLY" = "mask" ] || job "siamese_c${CROP}_${k}_s$s" siamese "$(test_of $k)" "$s" "$SHARDS_BIG"
      done
    done ;;
  seeds)
    for s in $SEEDS; do for k in $SETTINGS; do for m in post_only early siamese; do
      job "${m}_${k}_s$s" "$m" "$(test_of $k)" "$s" "$SHARDS"
    done; done; done
    for k in $SETTINGS; do job "siamese_${k}_scratch_s0" siamese "$(test_of $k)" 0 "$SHARDS" --no-pretrained; done ;;
  hazard)
    CTX="--context data/context_hazard.csv --context-dropout 0.3"
    for s in $SEEDS; do for k in $SETTINGS; do
      job "siamese_hz_${k}_s$s" siamese "$(test_of $k)" "$s" "$SHARDS" $CTX --context-features generic
      job "siamese_hztype_${k}_s$s" siamese "$(test_of $k)" "$s" "$SHARDS" $CTX --context-features generic_type
    done; done ;;
  lodo)
    for m in post_only siamese; do
      for d in guatemala-volcano hurricane-florence hurricane-harvey hurricane-matthew mexico-earthquake \
               midwest-flooding palu-tsunami santa-rosa-wildfire socal-fire; do
        job "${m}_lodo_${d}_s0" "$m" "$d" 0 "$SHARDS"
      done
    done ;;
  backbones)
    for b in mobilenet_v3_large efficientnet_b0 resnet34 resnet50; do
      job "siamese_${b}_michael_s0" siamese hurricane-michael 0 "$SHARDS" --backbone "$b"
    done ;;
  multimodal)
    CTX="--context data/context_ghsl.csv --context-dropout 0.3"
    for s in $SEEDS; do for k in $SETTINGS; do
      job "siamese_ctx_${k}_s$s" siamese "$(test_of $k)" "$s" "$SHARDS" $CTX --context-features log
    done; done
    for s in $SEEDS; do for k in $SETTINGS; do
      job "siamese_ctxrank_${k}_s$s" siamese "$(test_of $k)" "$s" "$SHARDS" $CTX --context-features rank
    done; done
    job siamese_ctx_michael_maskmatthew_s0 siamese hurricane-michael 0 "$SHARDS" $CTX --context-features log \
        --context-mask hurricane-matthew ;;
  extras)
    for s in $SEEDS; do for p in 0.1 0.2 0.4; do
      tag=$(awk "BEGIN{print int($p*100)}")
      job "siamese_michael_noise${tag}_s$s" siamese hurricane-michael "$s" "$SHARDS" --label-noise "$p"
    done; done
    for m in post_only siamese; do
      job "${m}_michael_nofloods_s0" "$m" hurricane-michael 0 "$SHARDS" --exclude-train $FLOODS
      job "${m}_randomsplit_s0" "$m" none 0 "$SHARDS" --random-split 0.12
    done
    for f in 0.1 0.25 0.5; do
      tag=$(awk "BEGIN{print int($f*100)}")
      job "siamese_michael_frac${tag}_s0" siamese hurricane-michael 0 "$SHARDS" --train-frac "$f"
    done ;;
  *) echo "unknown set $SET" >&2; exit 2 ;;
esac

n=${#J_NAME[@]}
order=$(seq 0 $((n - 1)))
[ "$REVERSE" = 1 ] && order=$(seq $((n - 1)) -1 0)
mkdir -p "$RUNS"
status="$RUNS/queue_$SET.log"
stamp() { date +%Y-%m-%dT%H:%M:%S; }
[ "$DRY" = 1 ] || echo "[$(stamp)] queue '$SET' started on $(hostname), $n jobs" >> "$status"
t_start=$(date +%s)

for i in $order; do
  name=${J_NAME[$i]}
  out="$RUNS/$name"
  if [ -f "$out/results.json" ]; then
    [ "$DRY" = 1 ] && echo "done     $name" || echo "[$(stamp)] skip  $name (already done)" >> "$status"
    continue
  fi
  # claim.txt = "<host> <pid>" of the queue training this run; skip only if that process is alive on this
  # machine (a claim left by a Colab session that died is ignored)
  if [ -f "$out/claim.txt" ]; then
    read -r c_host c_pid < "$out/claim.txt" || true
    if [ "${c_host:-}" = "$(hostname)" ] && [ -n "${c_pid:-}" ] && [ "$c_pid" != "$$" ] && kill -0 "$c_pid" 2>/dev/null; then
      [ "$DRY" = 1 ] && echo "running  $name" || echo "[$(stamp)] skip  $name (another queue is running it)" >> "$status"
      continue
    fi
  fi
  if [ "$DRY" = 1 ]; then
    [ -f "$out/last.pt" ] && echo "partial  $name (will resume)" || echo "todo     $name"
    continue
  fi
  if awk "BEGIN{exit !($MAX_HOURS > 0 && ($(date +%s) - $t_start) / 3600 > $MAX_HOURS)}"; then
    echo "[$(stamp)] stop: --max-hours $MAX_HOURS reached, $name and later jobs not started" | tee -a "$status"
    break
  fi
  mkdir -p "$out"
  echo "$(hostname) $$" > "$out/claim.txt"
  # shellcheck disable=SC2086  (test disasters and extra args are space-separated on purpose)
  args=(-m xbd_damage.train --shards "${J_SHARDS[$i]}" --model "${J_MODEL[$i]}" --test-disasters ${J_TEST[$i]}
        --epochs "$EPOCHS" --upsample 128 --batch-size 64 --workers "$WORKERS" --seed "${J_SEED[$i]}"
        --out "$out" --resume ${J_EXTRA[$i]})
  echo "[$(stamp)] start $name" | tee -a "$status"
  echo "=== $(stamp) $(hostname): $PY ${args[*]}" >> "$out/stdout.log"
  t0=$(date +%s)
  "$PY" "${args[@]}" 2>&1 | tee -a "$out/stdout.log"
  code=${PIPESTATUS[0]}
  mins=$(awk "BEGIN{printf \"%.1f\", ($(date +%s) - $t0) / 60}")
  line="[$(stamp)] done  $name  exit=$code  ${mins} min"
  if [ -f "$out/results.json" ]; then
    line+=$("$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(f\"  test macro-F1={r['test']['macro_f1']:.4f}  val macro-F1={r['best_val_macro_f1']:.4f}\")" "$out/results.json")
  fi
  echo "$line" | tee -a "$status"
  rm -f "$out/claim.txt"
done
[ "$DRY" = 1 ] || echo "[$(stamp)] queue '$SET' finished" >> "$status"
