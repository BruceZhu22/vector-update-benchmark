#!/usr/bin/env bash
# End-to-end smoke / small-scale run helper.
# Usage:
#   ./scripts/smoke_test.sh [algorithm] [dataset]
#   algorithm: hnsw | mnru | wolverine | greator | cleann | ipdiskann | lmdiskann | diskann
#   dataset:   sift (default) | gist
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

ALGO="${1:-hnsw}"
DATASET="${2:-sift}"
OUT="${ROOT}/results/smoke_${DATASET}_${ALGO}.log"
mkdir -p "${ROOT}/results"

case "${DATASET}" in
  sift)
    BIN="${ROOT}/build/tools/sift1m_dynamic_benchmark"
    DATA_PATH="${ROOT}/datasets/sift"
    DOWNLOAD_SCRIPT="${ROOT}/scripts/download_sift1m.sh"
    BASE_FILE="sift_base.fvecs"
    ;;
  gist)
    BIN="${ROOT}/build/tools/gist_dynamic_benchmark"
    DATA_PATH="${ROOT}/datasets/gist"
    DOWNLOAD_SCRIPT="${ROOT}/scripts/download_gist1m.sh"
    BASE_FILE="gist_base.fvecs"
    ;;
  *)
    echo "Unknown dataset: ${DATASET} (use sift or gist)" >&2
    exit 1
    ;;
esac

if [[ ! -x "${BIN}" ]]; then
  echo "Binary not found; building..."
  "${ROOT}/scripts/build.sh"
fi

if [[ ! -f "${DATA_PATH}/${BASE_FILE}" ]]; then
  echo "Dataset not found; downloading ${DATASET}..."
  "${DOWNLOAD_SCRIPT}"
fi

echo "Running smoke test: algorithm=${ALGO} dataset=${DATASET}"
echo "Log: ${OUT}"

"${BIN}" \
  --algorithm "${ALGO}" \
  --dataset-path "${DATA_PATH}" \
  --initial-size 10000 \
  --delete-size 1000 \
  --insert-size 1000 \
  --num-cycles 2 \
  --num-queries 100 \
  --k 10 \
  --target-recall 0.90 \
  --num-threads "$(nproc 2>/dev/null || echo 4)" \
  2>&1 | tee "${OUT}"

echo
echo "Smoke test finished. Inspect ${OUT}"
echo
echo "Examples:"
echo "  ./scripts/smoke_test.sh hnsw sift"
echo "  ./scripts/smoke_test.sh mnru sift"
echo "  ./scripts/smoke_test.sh wolverine gist"
echo "  DISKANN_VARIANT=greator ./scripts/build.sh && ./scripts/smoke_test.sh greator sift"
echo "  DISKANN_VARIANT=cleann  ./scripts/build.sh && ./scripts/smoke_test.sh cleann gist"
