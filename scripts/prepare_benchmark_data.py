"""
Converts official ADIA Lab / CrunchDAO Structural Break Real-Time Parquet files into
ragged compressed NumPy archives (`data/cache/train.npz` and `data/cache/test.npz`) and runs
closed-form LLL lattice screening (`src/grid_lr.py`) on `x_{i,-H_i:-1}` alone.

Expected files inside `--raw-dir` (obtainable via `crunch setup` or ADIA Lab competition portal):
  - `X_train.parquet`, `y_train_index.parquet`
  - `X_test.reduced.parquet`, `y_test_index.reduced.parquet`
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.grid_lr import detect_grid, series_logR


def convert_split(raw_dir: Path, out_npz: Path, x_file: str, y_file: str):
    t0 = time.time()
    X = pd.read_parquet(raw_dir / x_file).sort_index()
    yidx = pd.read_parquet(raw_dir / y_file)
    ids_all = X.index.get_level_values("id").to_numpy()
    values = X["value"].to_numpy(np.float64)
    period = X["period"].to_numpy()
    ids, start, counts = np.unique(ids_all, return_index=True, return_counts=True)
    H = np.array([int((period[s : s + c] == 1).sum()) for s, c in zip(start, counts)], dtype=np.int32)
    L = (counts - H).astype(np.int32)
    tau = yidx.loc[ids, "tau_index"].to_numpy().astype(np.int32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, ids=ids, values=values, start=start, H=H, L=L, tau=tau)
    print(f"  Saved `{out_npz}` ({len(ids):,} streams, {int(L.sum()):,} online ticks) in {time.time()-t0:.1f}s")
    return ids, values, start, H, L, tau


def screen_lattice_split(values: np.ndarray, start: np.ndarray, H: np.ndarray, L: np.ndarray):
    n = len(L)
    offs = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
    is_grid = np.zeros(n, dtype=bool)
    grid_logR = np.zeros(int(offs[-1]), dtype=np.float32)
    for i in range(n):
        s0, hi, li = int(start[i]), int(H[i]), int(L[i])
        xh = values[s0 : s0 + hi].astype(np.float64)
        xo = values[s0 + hi : s0 + hi + li].astype(np.float64)
        ok, g_val, c_val = detect_grid(xh)
        if ok and g_val > 0.0:
            is_grid[i] = True
            a, b = int(offs[i]), int(offs[i + 1])
            grid_logR[a:b] = (0.5 * np.clip(series_logR(xh, xo, g_val, c_val), -12.0, 12.0)).astype(np.float32)
    return is_grid, grid_logR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw", help="Directory containing ADIA Lab Parquet files")
    ap.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "cache", help="Output directory for ragged .npz caches")
    args = ap.parse_args()

    ids_tr, v_tr, st_tr, H_tr, L_tr, _ = convert_split(args.raw_dir, args.cache_dir / "train.npz", "X_train.parquet", "y_train_index.parquet")
    _, v_te, st_te, H_te, L_te, _ = convert_split(args.raw_dir, args.cache_dir / "test.npz", "X_test.reduced.parquet", "y_test_index.reduced.parquet")

    gkf = GroupKFold(n_splits=5)
    fold_ser = np.zeros(len(ids_tr), dtype=np.int8)
    for fk, (_, va_idx) in enumerate(gkf.split(np.zeros(len(ids_tr)), groups=ids_tr)):
        fold_ser[va_idx] = fk

    print("  Running closed-form LLL lattice screening (`Grid-LR`) on pre-break histories...")
    ig_tr, logR_tr = screen_lattice_split(v_tr, st_tr, H_tr, L_tr)
    ig_te, logR_te = screen_lattice_split(v_te, st_te, H_te, L_te)
    np.savez_compressed(
        args.cache_dir / "grid_and_folds.npz",
        fold_ser=fold_ser, is_grid_tr=ig_tr, pure_grid_logR_tr=logR_tr,
        is_grid_te=ig_te, pure_grid_logR_te=logR_te,
    )
    print(f"  Detected {int(ig_tr.sum())}/{len(ig_tr)} train and {int(ig_te.sum())}/{len(ig_te)} holdout lattice streams.")


if __name__ == "__main__":
    main()
