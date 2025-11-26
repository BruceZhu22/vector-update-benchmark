#!/bin/bash
# Download a smaller Text2Image OOD dataset (1M vectors)
# More manageable for development and testing

set -e

DATASET_DIR="${1:-datasets/text2image}"
mkdir -p "$DATASET_DIR"

echo "=============================================="
echo "Downloading Yandex Text2Image OOD Dataset (1M subset)"
echo "=============================================="
echo "This is an Out-of-Distribution (OOD) dataset where:"
echo "  - Base vectors: Image embeddings (200-dim, float32)"
echo "  - Query vectors: Text embeddings (different distribution)"
echo "=============================================="

# URLs from big-ann-benchmarks
BASE_URL="https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I"

cd "$DATASET_DIR"

echo ""
echo "Downloading base vectors (1M subset, ~800MB)..."
if [ ! -f "base.1M.fbin" ]; then
    wget -c "${BASE_URL}/base.1M.fbin" 2>/dev/null || curl -C - -O "${BASE_URL}/base.1M.fbin" 2>/dev/null || {
        echo "1M subset not available, trying to download 10M and will use subset..."
        if [ ! -f "base.10M.fbin" ]; then
            wget -c "${BASE_URL}/base.10M.fbin" || curl -C - -O "${BASE_URL}/base.10M.fbin"
        fi
    }
fi

echo ""
echo "Downloading query vectors (10K subset)..."
if [ ! -f "query.public.10K.fbin" ]; then
    wget -c "${BASE_URL}/query.public.10K.fbin" 2>/dev/null || curl -C - -O "${BASE_URL}/query.public.10K.fbin" 2>/dev/null || {
        echo "10K query subset not available, trying 100K..."
        if [ ! -f "query.public.100K.fbin" ]; then
            wget -c "${BASE_URL}/query.public.100K.fbin" || curl -C - -O "${BASE_URL}/query.public.100K.fbin"
        fi
    }
fi

echo ""
echo "Downloading ground truth (1M)..."
if [ ! -f "GT.public.1M.ibin" ]; then
    wget -c "${BASE_URL}/GT.public.1M.ibin" 2>/dev/null || curl -C - -O "${BASE_URL}/GT.public.1M.ibin" 2>/dev/null || {
        echo "1M GT not available, trying 10M..."
        if [ ! -f "GT.public.10M.ibin" ]; then
            wget -c "${BASE_URL}/GT.public.10M.ibin" || curl -C - -O "${BASE_URL}/GT.public.10M.ibin"
        fi
    }
fi

echo ""
echo "=============================================="
echo "Download complete!"
echo "Dataset location: $DATASET_DIR"
echo ""
echo "Files:"
ls -lh . 2>/dev/null || echo "Check $DATASET_DIR for downloaded files"
echo "=============================================="
