#!/usr/bin/env bash
# End-to-end smoke test of the fair harness (synthetic data; not paper-scale).
# Usage: ./scripts/smoke_test.sh [algorithm]
#   algorithm: hnsw | mnru | wolverine | greator | cleann | ipdiskann | lmdiskann | diskann
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

ALGO="${1:-hnsw}"
BIN="${ROOT}/build/tools/update_benchmark"
DATA_DIR="${ROOT}/datasets/synthetic"
OUT="${ROOT}/results/smoke_${ALGO}.log"
mkdir -p "${ROOT}/results"

if [[ ! -x "${BIN}" ]]; then
  echo "Binary not found; building..."
  "${ROOT}/scripts/build.sh"
fi

if [[ ! -f "${DATA_DIR}/base.fbin" ]]; then
  echo "Generating synthetic smoke dataset..."
  python3 "${ROOT}/scripts/gen_synthetic_fbin.py" --out-dir "${DATA_DIR}"
fi

THREADS="$(nproc 2>/dev/null || echo 4)"
echo "Running smoke test: algorithm=${ALGO}"
echo "Log: ${OUT}"

"${BIN}" \
  --algorithm "${ALGO}" \
  --mode insert \
  --base-path "${DATA_DIR}/base.fbin" \
  --query-path "${DATA_DIR}/query.fbin" \
  --update-path "${DATA_DIR}/base.fbin" \
  --update-offset 10000 \
  --base-size 10000 \
  --update-size 10000 \
  --epochs 2 \
  --queries 100 \
  --k 10 \
  --target95 0.90 \
  --threads "${THREADS}" \
  --skip-scratch \
  2>&1 | tee "${OUT}"

echo
echo "Smoke test finished. Inspect ${OUT}"
echo "Paper-scale fair 10M runs: see README.md section 4."
