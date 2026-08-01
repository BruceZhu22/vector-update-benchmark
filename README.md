# Vector Update Benchmark

Code for evaluating dynamic proximity-graph indexes for approximate nearest neighbor search (ANNS) under a **fair 10M** update protocol.

Algorithms: HNSW-Dynamic, MN-RU, Wolverine, Greator, CleANN, IP-DiskANN, LM-DiskANN, FreshDiskANN.

| Suite | Dim | Workloads |
|-------|-----|-----------|
| SIFT-10M | 128 | insert \(5{\to}10\)M, delete \(10{\to}5\)M, mixed \({\approx}7.5\)M |
| text2image | 200 | same |
| MS MARCO (wiki) | 1024 | same |
| LAION-I2I / LAION-OOD | 512 | same (OOD = T2I queries on the same base) |

Datasets, indexes, and result dumps are **not** shipped. Prepare embeddings locally, then run the harness below.

## Requirements

- Linux x86_64
- CMake ≥ 3.15, g++ with C++17, Make, OpenMP
- Python 3 + NumPy (smoke dataset only)
- Optional: Intel MKL (recommended for DiskANN-family builds)

```bash
sudo apt update
sudo apt install -y cmake g++ build-essential libaio-dev libgoogle-perftools-dev \
  libboost-all-dev pkg-config python3 python3-numpy
# Optional:
# sudo apt install -y libmkl-full-dev
```

## Quick start (smoke test)

Synthetic vectors only — verifies the build; not paper-scale.

```bash
chmod +x scripts/*.sh
./scripts/build.sh
./scripts/smoke_test.sh hnsw
```

## Algorithms

CLI names are lowercase. HNSW-family adapters link together; DiskANN-family variants are **mutually exclusive** (rebuild required).

| CLI name | Algorithm | Build flag |
|----------|-----------|------------|
| `hnsw` | HNSW-Dynamic | always on |
| `mnru` | MN-RU | always on |
| `wolverine` | Wolverine | always on |
| `greator` | Greator | `DISKANN_VARIANT=greator` (default) |
| `cleann` | CleANN | `DISKANN_VARIANT=cleann` |
| `ipdiskann` | IP-DiskANN | `DISKANN_VARIANT=ipdiskann` |
| `lmdiskann` | LM-DiskANN | `DISKANN_VARIANT=lmdiskann` |
| `diskann` | FreshDiskANN | `DISKANN_VARIANT=original` |

```bash
./scripts/smoke_test.sh hnsw
./scripts/smoke_test.sh mnru
./scripts/smoke_test.sh wolverine

DISKANN_VARIANT=cleann ./scripts/build.sh
./scripts/smoke_test.sh cleann

DISKANN_VARIANT=original ./scripts/build.sh
./scripts/smoke_test.sh diskann
```

```bash
./build/tools/update_benchmark --help
```

## Fair 10M runs

### Prepare datasets

Place embeddings under `datasets/` (or paths you pass on the CLI):

```text
datasets/sift10m/base.10M.fvecs          (+ query.fvecs)
datasets/text2image/base.10M.fbin        (+ query.10K.fbin)
datasets/wiki/base.10M.fbin              (+ query_iid.10K.fbin)
datasets/laion/base.100M.fbin            # or your 10M+ CLIP base
  query_i2i.10K.fbin / query_t2i.10K.fbin
```

Use `.fbin` (`int32 n, int32 d, float32 data`) or `.fvecs` as documented by the runner. Helper: `scripts/download_text2image.sh`.

### Build

```bash
DISKANN_VARIANT=greator ./scripts/build.sh
# rebuild when switching DiskANN-family algorithms
```

### Run one algorithm / mode

```bash
./build/tools/update_benchmark \
  --algorithm hnsw \
  --mode insert \
  --base-path ./datasets/text2image/base.10M.fbin \
  --query-path ./datasets/text2image/query.10K.fbin \
  --update-path ./datasets/text2image/base.10M.fbin \
  --update-offset 5000000 \
  --base-size 5000000 \
  --update-size 5000000 \
  --epochs 5 \
  --queries 1000 \
  --k 10 \
  --target95 0.95 \
  --threads 96 \
  --skip-scratch
```

Modes: `insert`, `delete`, `mixed`. `--skip-scratch` matches the fair protocol (size-matched Init proxy).

### Orchestrator

```bash
RESULTS_DIR=./results PARALLEL=1 \
  bash scripts/run_fair_multidataset.sh \
    --dataset text2image --modes insert,delete,mixed --threads 96
```

Supported `--dataset` values: `sift10m`, `text2image`, `wiki`, `laion5b`, `laion`, `msmarco`. Logs go under `RESULTS_DIR` (default `./results`).

## Layout

```text
adapters/      # Unified algorithm adapters
algorithms/    # Algorithm sources (vendored / submodules)
benchmark/     # Shared framework
configs/       # YAML configs
include/ src/  # Harness headers / core
tools/         # update_benchmark (+ optional precompute_gt)
scripts/       # build / smoke / fair runner
datasets/      # Local only (gitignored contents)
results/       # Local only (gitignored contents)
```

## Not included

- Fair-10M embedding dumps and ground-truth caches
- Pre-built indexes and paper-scale logs
- Older 1M-scale experiment drivers
