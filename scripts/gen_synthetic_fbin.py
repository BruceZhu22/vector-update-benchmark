#!/usr/bin/env python3
"""Write a tiny random .fbin matrix for harness smoke tests (no external download)."""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np


def write_fbin(path: Path, n: int, d: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, d), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<ii", n, d))
        f.write(data.tobytes())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="datasets/synthetic")
    p.add_argument("--n-base", type=int, default=20000)
    p.add_argument("--n-query", type=int, default=200)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.out_dir)
    write_fbin(out / "base.fbin", args.n_base, args.dim, args.seed)
    write_fbin(out / "query.fbin", args.n_query, args.dim, args.seed + 1)
    print(f"Wrote {out}/base.fbin and {out}/query.fbin")


if __name__ == "__main__":
    main()
