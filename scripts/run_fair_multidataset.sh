#!/usr/bin/env bash
# Unified fair update protocol for paper-scale 10M suites.
# Scales:
#   10m: insert 5→10M, delete 10→5M, mixed @7.5M
#   20m (optional, large LAION bases): insert 10→20, delete 20→10, mixed @15M
#
# Usage:
#   RESULTS_DIR=./results PARALLEL=1 \
#     bash scripts/run_fair_multidataset.sh --dataset text2image --modes insert,delete,mixed
#   bash scripts/run_fair_multidataset.sh --dataset sift10m --modes insert
#   bash scripts/run_fair_multidataset.sh --dataset laion --query t2i --modes mixed --scale 10m
#
# Build binaries first with scripts/build.sh (DISKANN_VARIANT as needed).
# Default binary path: ./build/tools/update_benchmark
# Override with BIN=/path/to/update_benchmark, or per-variant BUILD_ROOT.
set +e

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
RESULTS="${RESULTS_DIR:-$WS/results}"
THREADS="${THREADS:-96}"
EPOCHS="${EPOCHS:-5}"
QUERIES="${QUERIES:-1000}"
PARALLEL="${PARALLEL:-1}"   # 1 = serial, 2 = alternating pairs
DATASET="text2image"
MODES="insert,delete,mixed"
QUERY_KIND="iid"            # iid | t2i | i2i | ood | mmlu
ONLY_ALGOS="${ONLY:-}"
SCALE_FORCE="${SCALE:-}"
BIN_DEFAULT="${BIN:-$WS/build/tools/update_benchmark}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --query) QUERY_KIND="$2"; shift 2 ;;
    --scale) SCALE_FORCE="$2"; shift 2 ;;
    --only) ONLY_ALGOS="$2"; shift 2 ;;
    --ts) TS="$2"; shift 2 ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

export OMP_NUM_THREADS="$THREADS"
export OMP_DYNAMIC=false

LOG="${LOG:-$RESULTS/prepared/${DATASET}_${QUERY_KIND}_${TS}.log}"
mkdir -p "$RESULTS/prepared" "$RESULTS/${DATASET}_logs"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

resolve_paths(){
  case "$DATASET" in
    sift10m|sift10M)
      DATASET=sift10m
      BASE="$WS/datasets/sift10m/base.10M.fvecs"
      QUERY="$WS/datasets/sift10m/query.fvecs"
      ;;
    text2image|t2i)
      DATASET=text2image
      BASE="$WS/datasets/text2image/base.10M.fbin"
      QUERY="$WS/datasets/text2image/query.10K.fbin"
      ;;
    wiki)
      BASE="$WS/datasets/wiki/base.10M.fbin"
      if [[ "$QUERY_KIND" == "iid" ]]; then
        QUERY="$WS/datasets/wiki/query_iid.10K.fbin"
      else
        QUERY="$WS/datasets/wiki/query.10K.fbin"
      fi
      ;;
    laion5b)
      BASE="$WS/datasets/laion5b/base.10M.fbin"
      if [[ "$QUERY_KIND" == "iid" || "$QUERY_KIND" == "i2i" ]]; then
        QUERY="$WS/datasets/laion5b/query_i2i.10K.fbin"
      else
        QUERY="$WS/datasets/laion5b/query_t2i.10K.fbin"
      fi
      ;;
    laion|laion400m)
      DATASET=laion
      BASE="$WS/datasets/laion/base.100M.fbin"
      if [[ "$QUERY_KIND" == "t2i" || "$QUERY_KIND" == "ood" ]]; then
        QUERY="$WS/datasets/laion/query_t2i.100K.fbin"
      else
        QUERY="$WS/datasets/laion/query_i2i.10K.fbin"
      fi
      ;;
    msmarco|msmacro)
      DATASET=msmarco
      BASE="$WS/datasets/msmarco/base.10M.fvecs"
      QUERY="$WS/datasets/msmarco/query.1K.fvecs"
      ;;
    *) log "Unsupported dataset: $DATASET (use sift10m|text2image|wiki|laion5b|laion|msmarco)"; exit 1 ;;
  esac
  for p in "$BASE" "$QUERY"; do
    [[ -e $p ]] || { log "MISSING $p"; exit 1; }
  done
}

pick_scale(){
  local npoints
  npoints=$(python3 - <<PY
import struct, os
path="$BASE"
sz=os.path.getsize(path)
with open(path,"rb") as f:
  if path.endswith(".fbin"):
    n,d=struct.unpack("II", f.read(8))
  else:
    d=struct.unpack("<i", f.read(4))[0]
    n=sz // (4 + d*4)
print(n)
PY
)
  if [[ "$SCALE_FORCE" == "20m" ]] || { [[ -z "$SCALE_FORCE" ]] && (( npoints >= 20000000 )); }; then
    SCALE=20m
    INSERT_BASE=10000000; INSERT_UPD=10000000; INSERT_OFF=10000000
    DELETE_BASE=10000000; DELETE_UPD=10000000
    MIX_BASE=15000000; MIX_UPD=5000000
  elif [[ "$SCALE_FORCE" == "10m" ]] || (( npoints >= 10000000 )); then
    SCALE=10m
    INSERT_BASE=5000000; INSERT_UPD=5000000; INSERT_OFF=5000000
    DELETE_BASE=5000000; DELETE_UPD=5000000
    MIX_BASE=7500000; MIX_UPD=2500000
  else
    log "ERROR: $DATASET npoints=$npoints < 10M (paper protocol is fair-10M; use --scale 10m only if base is large enough)"; exit 1
  fi
  GT_ROOT="$RESULTS/gt_${DATASET}_${QUERY_KIND}_${SCALE}"
  mkdir -p "$GT_ROOT/insert" "$GT_ROOT/delete" "$GT_ROOT/mixed"
  log "Dataset=$DATASET query=$QUERY_KIND npoints=$npoints SCALE=$SCALE"
  log "  insert ${INSERT_BASE}->$((INSERT_BASE+INSERT_UPD)) off=$INSERT_OFF"
  log "  delete $((DELETE_BASE+DELETE_UPD))->${DELETE_BASE}"
  log "  mixed  base=${MIX_BASE} upd=${MIX_UPD}"
}

# Prefer a single build/ from scripts/build.sh. Optional per-variant dirs if set.
bin_for(){
  local algo="$1"
  case "$algo" in
    hnsw|mnru|wolverine)
      if [[ -x "$WS/build/tools/update_benchmark" ]]; then
        echo "$WS/build/tools/update_benchmark"
      else
        echo "$BIN_DEFAULT"
      fi
      ;;
    greator|ipdiskann|lmdiskann|cleann|diskann)
      # If reviewer keeps separate build trees, honor BUILD_<VARIANT>.
      local alt=""
      case "$algo" in
        greator) alt="${BUILD_GREATOR:-}" ;;
        ipdiskann) alt="${BUILD_IPDISKANN:-}" ;;
        lmdiskann) alt="${BUILD_LMDISKANN:-}" ;;
        cleann) alt="${BUILD_CLEANN:-}" ;;
        diskann) alt="${BUILD_DISKANN:-}" ;;
      esac
      if [[ -n "$alt" && -x "$alt" ]]; then
        echo "$alt"
      elif [[ -x "$WS/build/tools/update_benchmark" ]]; then
        echo "$WS/build/tools/update_benchmark"
      else
        echo "$BIN_DEFAULT"
      fi
      ;;
  esac
}

should_run(){
  local a="$1"
  [[ -z "$ONLY_ALGOS" ]] && return 0
  [[ ",$ONLY_ALGOS," == *",$a,"* ]] && return 0
  return 1
}

run_one(){
  local algo=$1 mode=$2
  should_run "$algo" || return 0
  local bin; bin=$(bin_for "$algo")
  [[ -x $bin ]] || { log "SKIP $algo missing bin ($bin). Build with: DISKANN_VARIANT=... ./scripts/build.sh"; return 0; }
  local out="$RESULTS/${DATASET}_logs/${algo}_${QUERY_KIND}_${mode}_${TS}.txt"
  local args=(--queries "$QUERIES" --k 10 --target95 0.95 --target90 0.90
              --threads "$THREADS" --epochs "$EPOCHS"
              --base-path "$BASE" --query-path "$QUERY" --skip-scratch)
  case "$mode" in
    insert)
      args+=(--base-size "$INSERT_BASE" --update-size "$INSERT_UPD"
             --update-path "$BASE" --update-offset "$INSERT_OFF"
             --gt-dir "$GT_ROOT/insert")
      ;;
    delete)
      args+=(--base-size "$DELETE_BASE" --update-size "$DELETE_UPD"
             --gt-dir "$GT_ROOT/delete")
      ;;
    mixed)
      local per=$(( MIX_UPD / EPOCHS ))
      args+=(--base-size "$MIX_BASE" --update-size "$MIX_UPD"
             --delete-per-epoch "$per" --insert-per-epoch "$per"
             --update-path "$BASE" --update-offset "$MIX_BASE"
             --gt-dir "$GT_ROOT/mixed")
      ;;
  esac
  log START "$algo" "$mode"
  OMP_NUM_THREADS="$THREADS" "$bin" --algorithm "$algo" --mode "$mode" "${args[@]}" >"$out" 2>&1
  log DONE "$algo" "$mode" exit=$?
}

PAIRS=(
  "hnsw:greator"
  "mnru:ipdiskann"
  "wolverine:lmdiskann"
  "diskann:cleann"
)
ALGOS_SERIAL=(hnsw mnru wolverine greator ipdiskann lmdiskann diskann cleann)

run_mode(){
  local mode=$1
  log "===== MODE $mode PARALLEL=$PARALLEL ====="
  if [[ "$PARALLEL" -ge 2 ]]; then
    for pair in "${PAIRS[@]}"; do
      local a="${pair%%:*}" b="${pair##*:}"
      should_run "$a" || should_run "$b" || continue
      log WAVE "$a" + "$b"
      run_one "$a" "$mode" &
      local pida=$!
      run_one "$b" "$mode" &
      local pidb=$!
      wait $pida; wait $pidb
      log WAVE_DONE "$a" "$b"
    done
  else
    for a in "${ALGOS_SERIAL[@]}"; do
      run_one "$a" "$mode"
    done
  fi
}

resolve_paths
pick_scale
log "=== fair multidataset $DATASET/$QUERY_KIND threads=$THREADS ==="
IFS=',' read -ra MODE_ARR <<< "$MODES"
for mode in "${MODE_ARR[@]}"; do
  run_mode "$mode"
done
log ALL_DONE_${DATASET}_${QUERY_KIND}
