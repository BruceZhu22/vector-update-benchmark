#!/usr/bin/env bash
# Scale protocol for update_benchmark across datasets.
#
# If base file has >= 20M vectors (e.g. LAION-100M):
#   insert: 10M -> 20M   (base=10M, update=10M, offset=10M)
#   delete: 20M -> 10M   (build 20M, delete 10M)
#   mixed:  15M sliding  (base=15M, balanced delete=insert per epoch)
#
# If base has >= 10M but < 20M (e.g. text2image-10M), OR SCALE=10m forced:
#   insert:  5M -> 10M
#   delete: 10M ->  5M
#   mixed:  7.5M sliding window (same mid-point proportion)
#
# Usage:
#   bash scripts/run_scale_protocol.sh --dataset text2image --modes insert,delete,mixed
#   bash scripts/run_scale_protocol.sh --dataset laion --modes insert
#   SCALE=10m bash scripts/run_scale_protocol.sh --dataset laion --modes delete,mixed

set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATE=$(date +%Y%m%d_%H%M%S)
RESULTS="${RESULTS_DIR:-$WORKSPACE/results}"
THREADS="${THREADS:-96}"
EPOCHS="${EPOCHS:-5}"
QUERIES="${QUERIES:-1000}"
SKIP_SCRATCH="${SKIP_SCRATCH:-1}"
DATASET="text2image"
MODES="insert,delete,mixed"
ONLY_ALGOS="${ONLY:-}"
SCALE_FORCE="${SCALE:-}"   # "10m" | "20m" | empty=auto

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --scale) SCALE_FORCE="$2"; shift 2 ;;
    --only) ONLY_ALGOS="$2"; shift 2 ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS"
log() { echo "[$(date '+%F %T')] $*"; }

# Resolve paths + npoints
case "$DATASET" in
  laion)
    BASE="$WORKSPACE/datasets/laion/base.100M.fbin"
    QUERY="$WORKSPACE/datasets/laion/query_i2i.10K.fbin"
    ;;
  text2image|t2i)
    DATASET=text2image
    BASE="$WORKSPACE/datasets/text2image/base.10M.fbin"
    QUERY="$WORKSPACE/datasets/text2image/query.10K.fbin"
    ;;
  *)
    echo "Unsupported dataset: $DATASET (use laion|text2image)"; exit 1 ;;
esac

npoints=$(python3 - <<PY
import struct
with open("$BASE","rb") as f:
  n,d=struct.unpack("II", f.read(8))
print(n)
PY
)
log "Dataset=$DATASET base=$BASE npoints=$npoints"

# Pick scale
if [[ "$SCALE_FORCE" == "20m" ]] || { [[ -z "$SCALE_FORCE" ]] && (( npoints >= 20000000 )); }; then
  SCALE=20m
  INSERT_BASE=10000000; INSERT_UPD=10000000; INSERT_OFF=10000000
  DELETE_BASE=10000000; DELETE_UPD=10000000   # build base+upd=20M then delete upd
  MIX_BASE=15000000; MIX_UPD=5000000          # 5 epochs × 1M del/ins keeps ~15M
elif [[ "$SCALE_FORCE" == "10m" ]] || (( npoints >= 10000000 )); then
  SCALE=10m
  INSERT_BASE=5000000; INSERT_UPD=5000000; INSERT_OFF=5000000
  DELETE_BASE=5000000; DELETE_UPD=5000000     # build 10M, delete 5M → 5M
  MIX_BASE=7500000; MIX_UPD=2500000           # 5 epochs × 0.5M del/ins keeps ~7.5M
else
  echo "ERROR: $DATASET has only $npoints vectors; need >=10M for this protocol"
  exit 1
fi

log "SCALE=$SCALE"
log "  insert: ${INSERT_BASE} -> $((INSERT_BASE+INSERT_UPD)) (offset=$INSERT_OFF)"
log "  delete: $((DELETE_BASE+DELETE_UPD)) -> ${DELETE_BASE}"
log "  mixed:  base=${MIX_BASE}, update=${MIX_UPD} (balanced sliding @ mid)"

GT_DIR="$RESULTS/${DATASET}_${SCALE}_gt"
mkdir -p "$GT_DIR"

COMMON_TAIL=(
  --queries "$QUERIES" --k 10 --target95 0.95 --target90 0.90
  --threads "$THREADS" --epochs "$EPOCHS"
  --base-path "$BASE" --query-path "$QUERY"
  --gt-dir "$GT_DIR"
)
if [[ "$SKIP_SCRATCH" == "1" ]]; then
  COMMON_TAIL+=(--skip-scratch)
fi

# Build dirs (reuse fair builds if present)
bin_for() {
  local algo="$1"
  case "$algo" in
    hnsw|mnru|wolverine) echo "$WORKSPACE/build_fair_none/tools/update_benchmark" ;;
    greator) echo "$WORKSPACE/build_fair_greator/tools/update_benchmark" ;;
    ipdiskann) echo "$WORKSPACE/build_fair_ipdiskann/tools/update_benchmark" ;;
    lmdiskann) echo "$WORKSPACE/build_fair_lmdiskann/tools/update_benchmark" ;;
    cleann) echo "$WORKSPACE/build_fair_cleann/tools/update_benchmark" ;;
    diskann) echo "$WORKSPACE/build_fair_original/tools/update_benchmark" ;;
    *) return 1 ;;
  esac
}

ALGOS=(hnsw mnru wolverine greator ipdiskann lmdiskann cleann diskann)
should_run() {
  local a="$1"
  [[ -z "$ONLY_ALGOS" ]] && return 0
  [[ ",$ONLY_ALGOS," == *",$a,"* ]] && return 0
  return 1
}

run_mode() {
  local algo="$1" mode="$2"
  local bin; bin=$(bin_for "$algo")
  [[ -x "$bin" ]] || { log "SKIP $algo: missing $bin"; return 0; }
  local out="$RESULTS/${DATASET}_${SCALE}_${algo}_${mode}_${DATE}.txt"
  local args=()
  case "$mode" in
    insert)
      args=(--base-size "$INSERT_BASE" --update-size "$INSERT_UPD"
            --update-path "$BASE" --update-offset "$INSERT_OFF")
      ;;
    delete)
      args=(--base-size "$DELETE_BASE" --update-size "$DELETE_UPD"
            --update-path "$BASE" --update-offset "$DELETE_BASE")
      ;;
    mixed)
      # keep size ≈ MIX_BASE: delete_per_epoch == insert_per_epoch == MIX_UPD/EPOCHS
      local per=$(( MIX_UPD / EPOCHS ))
      args=(--base-size "$MIX_BASE" --update-size "$MIX_UPD"
            --delete-per-epoch "$per" --insert-per-epoch "$per"
            --update-path "$BASE" --update-offset "$MIX_BASE")
      ;;
    *) echo "bad mode $mode"; return 1 ;;
  esac

  log "=== $algo $mode → $out ==="
  "$bin" --algorithm "$algo" --mode "$mode" "${args[@]}" "${COMMON_TAIL[@]}" \
    2>&1 | tee "$out"
  log "DONE $algo $mode"
}

IFS=',' read -ra MODE_ARR <<< "$MODES"
for algo in "${ALGOS[@]}"; do
  should_run "$algo" || continue
  for mode in "${MODE_ARR[@]}"; do
    run_mode "$algo" "$mode"
  done
done

log "All requested runs finished. Results: $RESULTS"
