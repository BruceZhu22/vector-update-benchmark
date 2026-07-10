#!/usr/bin/env bash
# Build the benchmark framework and selected algorithm adapters.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT}/build"
JOBS="$(nproc 2>/dev/null || echo 4)"

# Default: HNSW + MN-RU + Wolverine + one DiskANN-family variant.
# DiskANN-family algorithms share a namespace; only one variant can be linked at a time.
# Variants: greator | original | cleann | ipdiskann | lmdiskann | none
VARIANT="${DISKANN_VARIANT:-greator}"

# Extra CMake targets (space-separated). Default builds the two public-dataset drivers.
TARGETS="${BUILD_TARGETS:-sift1m_dynamic_benchmark gist_dynamic_benchmark}"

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
echo "Binaries under: ${BUILD_DIR}/tools/"
echo
echo "Switch DiskANN-family algorithm (rebuild required):"
echo "  DISKANN_VARIANT=cleann ./scripts/build.sh"
echo "  DISKANN_VARIANT=ipdiskann ./scripts/build.sh"
echo "  DISKANN_VARIANT=lmdiskann ./scripts/build.sh"
echo "  DISKANN_VARIANT=original ./scripts/build.sh"
echo "  DISKANN_VARIANT=none ./scripts/build.sh"
echo
echo "Also build LAION driver (needs a prepared LAION embedding dump):"
echo "  BUILD_TARGETS='sift1m_dynamic_benchmark gist_dynamic_benchmark laion_benchmark' ./scripts/build.sh"
