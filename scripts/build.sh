#!/usr/bin/env bash
# Build the fair-10M paper harness (update_benchmark) and selected adapters.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT}/build"
JOBS="$(nproc 2>/dev/null || echo 4)"

# DiskANN-family algorithms share a namespace; only one variant can be linked at a time.
# Variants: greator | original | cleann | ipdiskann | lmdiskann | none
VARIANT="${DISKANN_VARIANT:-greator}"
TARGETS="${BUILD_TARGETS:-update_benchmark}"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DDISKANN_VARIANT="${VARIANT}" \
  -DBUILD_HNSW=ON \
  -DBUILD_MNRU=ON \
  -DBUILD_WOLVERINE=ON \
  -DBUILD_TESTS=OFF \
  -DBUILD_TOOLS=ON

# shellcheck disable=SC2086
cmake --build . -j"${JOBS}" --target ${TARGETS}

echo
echo "Build finished."
echo "DiskANN variant linked: ${VARIANT}"
echo "Targets: ${TARGETS}"
echo "Binary: ${BUILD_DIR}/tools/update_benchmark"
echo
echo "Switch DiskANN-family algorithm (rebuild required):"
echo "  DISKANN_VARIANT=cleann ./scripts/build.sh"
echo "  DISKANN_VARIANT=ipdiskann ./scripts/build.sh"
echo "  DISKANN_VARIANT=lmdiskann ./scripts/build.sh"
echo "  DISKANN_VARIANT=original ./scripts/build.sh   # FreshDiskANN (CLI name: diskann)"
echo "  DISKANN_VARIANT=none ./scripts/build.sh"
