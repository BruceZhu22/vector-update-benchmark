#!/bin/bash
# Download Yandex Text2Image OOD dataset
# This is the canonical Out-of-Distribution dataset from NeurIPS'23 Big-ANN Benchmarks

set -e

DATASET_DIR="${1:-datasets/text2image}"
mkdir -p "$DATASET_DIR"

echo "=============================================="
echo "Downloading Yandex Text2Image OOD Dataset"
echo "=============================================="
echo "This is an Out-of-Distribution (OOD) dataset where:"
echo "  - Base vectors: Image embeddings (200-dim, float32)"
echo "  - Query vectors: Text embeddings (different distribution)"
echo "  - Size: 10M base vectors, 100K queries"
echo "=============================================="

# URLs from big-ann-benchmarks
BASE_URL="https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I"

# Check if files already exist
if [ -f "$DATASET_DIR/base.10M.fbin" ] && [ -f "$DATASET_DIR/query.public.100K.fbin" ]; then
    echo "Dataset already downloaded. Skipping..."
    exit 0
fi

cd "$DATASET_DIR"

echo ""
echo "Downloading base vectors (10M vectors, ~8GB)..."
if [ ! -f "base.10M.fbin" ]; then
    wget -c "${BASE_URL}/base.10M.fbin" || curl -C - -O "${BASE_URL}/base.10M.fbin"
fi

echo ""
echo "Downloading query vectors (100K vectors)..."
if [ ! -f "query.public.100K.fbin" ]; then
    wget -c "${BASE_URL}/query.public.100K.fbin" || curl -C - -O "${BASE_URL}/query.public.100K.fbin"
fi

echo ""
echo "Downloading ground truth..."
if [ ! -f "GT.public.10M.ibin" ]; then
    wget -c "${BASE_URL}/GT.public.10M.ibin" || curl -C - -O "${BASE_URL}/GT.public.10M.ibin"
fi

echo ""
echo "=============================================="
echo "Download complete!"
echo "Dataset location: $DATASET_DIR"
echo ""
echo "Files:"
ls -lh "$DATASET_DIR"
echo "=============================================="
