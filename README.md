# Dynamic Graph ANNS Benchmark Artifact
# Anonymous artifact for double-blind review

This repository contains the source code and scripts used in our experimental survey of **dynamic proximity-graph indexes for approximate nearest neighbor search (ANNS)**.

It provides a unified harness for comparing dynamic graph-ANNS algorithms under insert / delete / mixed update workloads with a fixed-recall evaluation protocol.

> **Note.** Full paper-scale result logs and large datasets are **not** included. Reviewers can download public datasets (SIFT1M / GIST1M) and run smoke or larger workloads with the instructions below.

## 1. Requirements

- Linux x86_64
- CMake >= 3.15, g++ with C++17, Make, OpenMP
- Optional: Intel MKL (recommended for DiskANN-family builds)
- `wget` or `curl`

```bash
sudo apt update
sudo apt install -y cmake g++ build-essential libaio-dev libgoogle-perftools-dev \
  libboost-all-dev pkg-config
# Optional for DiskANN-family algorithms:
# sudo apt install -y libmkl-full-dev
```

## 2. Quick start

```bash
chmod +x scripts/*.sh
./scripts/build.sh
./scripts/smoke_test.sh hnsw sift
```

Smoke test = 10K vectors, 2 update cycles. It verifies the harness; it is **not** a paper-scale reproduction.

## 3. How to run other algorithms

CLI names are lowercase. HNSW-family algorithms are linked together; DiskANN-family algorithms are **mutually exclusive** and require a rebuild.

| CLI name | Display name | Build flag |
|----------|--------------|------------|
| `hnsw` | HNSW | always on |
| `mnru` | MN-RU | always on |
| `wolverine` | Wolverine | always on |
| `greator` | Greator | `DISKANN_VARIANT=greator` (default) |
| `cleann` | CleANN | `DISKANN_VARIANT=cleann` |
| `ipdiskann` | IP-DiskANN | `DISKANN_VARIANT=ipdiskann` |
| `lmdiskann` | LM-DiskANN | `DISKANN_VARIANT=lmdiskann` |
| `diskann` | FreshDiskANN | `DISKANN_VARIANT=original` |

Examples:

```bash
# HNSW-family (no rebuild needed after the default build)
./scripts/smoke_test.sh hnsw sift
./scripts/smoke_test.sh mnru sift
./scripts/smoke_test.sh wolverine sift

# DiskANN-family: rebuild, then run
DISKANN_VARIANT=greator ./scripts/build.sh
./scripts/smoke_test.sh greator sift

DISKANN_VARIANT=cleann ./scripts/build.sh
./scripts/smoke_test.sh cleann sift

DISKANN_VARIANT=ipdiskann ./scripts/build.sh
./scripts/smoke_test.sh ipdiskann sift

DISKANN_VARIANT=lmdiskann ./scripts/build.sh
./scripts/smoke_test.sh lmdiskann sift

DISKANN_VARIANT=original ./scripts/build.sh
./scripts/smoke_test.sh diskann sift
```

List algorithms available in the current binary:

```bash
./build/tools/sift1m_dynamic_benchmark --help
# (prints the registered adapter names at startup)
```

## 4. How to run other datasets

### Public datasets with download scripts

| Dataset | Download | Driver binary | Smoke command |
|---------|----------|---------------|---------------|
| SIFT1M (`d=128`) | `./scripts/download_sift1m.sh` | `sift1m_dynamic_benchmark` | `./scripts/smoke_test.sh hnsw sift` |
| GIST1M (`d=960`) | `./scripts/download_gist1m.sh` | `gist_dynamic_benchmark` | `./scripts/smoke_test.sh hnsw gist` |

```bash
# GIST smoke test
./scripts/download_gist1m.sh
./scripts/smoke_test.sh hnsw gist
./scripts/smoke_test.sh wolverine gist
```

### Larger (near paper-scale) runs on SIFT / GIST

```bash
./scripts/download_sift1m.sh
./build/tools/sift1m_dynamic_benchmark \
  --algorithm hnsw \
  --dataset-path ./datasets/sift \
  --initial-size 900000 \
  --delete-size 50000 \
  --insert-size 50000 \
  --num-cycles 5 \
  --num-queries 1000 \
  --k 10 \
  --target-recall 0.95 \
  --num-threads 48

./scripts/download_gist1m.sh
./build/tools/gist_dynamic_benchmark \
  --algorithm hnsw \
  --dataset-path ./datasets/gist \
  --initial-size 900000 \
  --delete-size 50000 \
  --insert-size 50000 \
  --num-cycles 5 \
  --num-queries 1000 \
  --k 10 \
  --target-recall 0.95 \
  --num-threads 48
```

### LAION / DEEP / OOD (not auto-downloaded)

These require large embedding dumps prepared outside this artifact:

| Setting | Driver | Notes |
|---------|--------|-------|
| LAION-1M / LAION-OOD | `laion_benchmark` | Build with `BUILD_TARGETS='... laion_benchmark' ./scripts/build.sh`; place CLIP embeddings under `datasets/laion/` following the tool's expected layout |
| DEEP-10M | `deep10m_benchmark` / `deep10m_fast_benchmark` | Place Deep1B subset under `datasets/deep10M/` |

We omit these dumps to keep the anonymous artifact small. Reviewers who already have the public embeddings can point the corresponding driver at their local path.

## 5. Repository layout

```
adapters/      # Unified adapters
algorithms/    # Trimmed algorithm sources
benchmark/     # Framework
configs/       # YAML configs
include/ src/  # Shared harness
tools/         # Benchmark entry points
scripts/       # build / download / smoke_test
datasets/      # Populated by download scripts
results/       # Local logs
```

## 6. What is intentionally omitted

- Paper-scale experimental logs and plots
- Pre-built indexes and raw result dumps
- Batch orchestration / figure-generation scripts
- LAION / DEEP embedding dumps

## 7. Anonymity

Prepared for double-anonymous review: author-identifying metadata and git history were removed from this release.
