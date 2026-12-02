"""
MapReduce parallel data pipeline - parallel CSV loading and window construction.

Map  : each MPI worker loads + windows its own AAV client CSVs in parallel
Reduce: master collects window counts, builds VTOL test set
"""

import os
import glob
import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import config

warnings.filterwarnings ("ignore")

# Low-level CSV helpers (Algorithm 1 from base paper)
def _find_ts_col (df: pd.DataFrame) -> Optional [str]:
    for c in ["timestamp", "time_boot_ms", "time_usec", "TimeUS",
              "timestamp_sample", "Timestamp", "time", "Time"]:
        if c in df.columns:
            return c
    for c in df.select_dtypes (include =  [np.number]).columns:
        col = df [c].dropna ()
        if len (col) > 1 and col.is_monotonic_increasing:
            return c
    return None


def _read_csv (path: str) -> Optional [pd.DataFrame]:
    try:
        df = pd.read_csv (path, low_memory = False)
        df = df.select_dtypes (include =  [np.number])
        return df if len (df.columns) >=  2 and len (df) >=  10 else None
    except Exception:
        return None


def _merge_class_folder (folder: str) -> pd.DataFrame:
    """Algorithm 1: merge all CSVs in folder on timestamp."""
    csv_files = (glob.glob (os.path.join (folder, "**", "*.csv"), recursive = True)
                 or glob.glob (os.path.join (folder, "*.csv")))
    if not csv_files:
        return pd.DataFrame ()

    frames: Dict [str, pd.DataFrame] = {}
    seen_cols: List [str] = []

    def _load_one (path):
        df = _read_csv (path)
        if df is None:
            return None, None
        ts = _find_ts_col (df)
        stem = Path (path).stem [-30:]
        if ts:
            df = df.rename (columns = {ts: "timestamp"}).set_index ("timestamp")
        else:
            df.index = pd.RangeIndex (len (df))
        df = df [~df.index.duplicated (keep = "first")]
        return stem, df

    with ThreadPoolExecutor (max_workers = 8) as ex:
        futures = {ex.submit (_load_one, p): p for p in csv_files}
        for fut in as_completed (futures):
            stem, df = fut.result ()
            if df is None:
                continue
            new_cols = []
            for c in df.columns:
                new_cols.append (f"{c}__{stem}" if c in seen_cols else c)
            df.columns = new_cols
            seen_cols.extend (new_cols)
            frames [stem] = df

    if not frames:
        return pd.DataFrame ()

    merged = list (frames.values ()) [0]
    for df in list (frames.values ()) [1:]:
        try:
            merged = merged.join (df, how = "outer", rsuffix = "_dup")
        except Exception:
            pass

    merged = merged.sort_index ()
    merged = merged.interpolate (method = "linear", limit_direction = "both")
    merged = merged.replace ([np.inf, -np.inf], np.nan)
    merged = merged.dropna (axis = 1, how = "any")
    merged = merged.select_dtypes (include =  [np.number])
    merged = merged.loc [:, ~merged.columns.str.endswith ("_dup")]
    return merged

# Windowing
def _make_windows (df: pd.DataFrame, label: int,
                  win: int, stride: int) -> Tuple [np.ndarray, np.ndarray]:
    X, y = [], []
    data = df.values.astype (np.float32)
    for start in range (0, len (data) - win, stride):
        X.append (data [start: start + win])
        y.append (label)
    return np.array (X, dtype = np.float32), np.array (y, dtype = np.int64)

# MAP worker: load one AAV client (called on each MPI worker)
def map_load_client (aav_folder: str, client_name: str,
                    win: int = config.WINDOW_LEN,
                    stride: int = config.WINDOW_STRIDE,
                    max_windows: int = config.MAX_WINDOWS
                    ) -> Tuple [np.ndarray, np.ndarray, List [str]]:
    """
    MAP phase: load Normal + GPS Spoofing + Ping DoS for one AAV.
    Returns X (windows × timesteps × features), y, feature_names.
    """
    t0 = time.time ()
    Xs, ys = [], []

    available_classes = []
    for cls_name, label in config.CLASS_MAP.items ():
        cls_dir = os.path.join (aav_folder, cls_name)
        if os.path.isdir (cls_dir):
            available_classes.append ((cls_name, label, cls_dir))

    if not available_classes:
        print (f" [{client_name}] WARNING: no class folders found in {aav_folder}")
        return np.zeros ((0,), dtype = np.float32), np.zeros ((0,), dtype = np.int64), []

    # Load all classes, record feature sets
    class_dfs: Dict [str, pd.DataFrame] = {}
    for cls_name, label, cls_dir in available_classes:
        df = _merge_class_folder (cls_dir)
        if not df.empty:
            class_dfs [cls_name] = (df, label)

    if not class_dfs:
        return np.zeros ((0,), dtype = np.float32), np.zeros ((0,), dtype = np.int64), []

    # Intersect feature columns across all loaded classes
    all_feat_sets = [set (df.columns) for df, _ in class_dfs.values ()]
    common_feats  = sorted (set.intersection (*all_feat_sets))

    if not common_feats:
        common_feats = list (list (class_dfs.values ()) [0][0].columns)

    feat_names = common_feats

    # Build windows per class
    per_class_X: Dict [str, np.ndarray] = {}
    per_class_y: Dict [str, np.ndarray] = {}
    for cls_name, (df, label) in class_dfs.items ():
        df_aligned = df [common_feats]
        xw, yw = _make_windows (df_aligned, label, win, stride)
        per_class_X [cls_name] = xw
        per_class_y [cls_name] = yw

    # Balance: subsample to min class count (capped at max_windows//n_classes)
    n_cls = len (per_class_X)
    per_cls_cap = max_windows // n_cls
    min_cnt = min (min (len (v) for v in per_class_X.values ()), per_cls_cap)

    rng = np.random.default_rng (config.SEED)
    for cls_name in list (per_class_X.keys ()):
        xw, yw = per_class_X [cls_name], per_class_y [cls_name]
        if len (xw) > min_cnt:
            idx = rng.choice (len (xw), min_cnt, replace = False)
            per_class_X [cls_name] = xw [idx]
            per_class_y [cls_name] = yw [idx]
        Xs.append (per_class_X [cls_name])
        ys.append (per_class_y [cls_name])

    X = np.concatenate (Xs, axis = 0)
    y = np.concatenate (ys, axis = 0)

    # Shuffle
    perm = rng.permutation (len (X))
    X, y = X [perm], y [perm]

    elapsed = time.time () - t0
    total_win = sum (len (v) for v in per_class_X.values ())
    print (f" [MAP][{client_name}] {total_win} windows "
          f"| {len (feat_names)} features | {elapsed:.1f}s", flush = True)

    return X, y, feat_names

# REDUCE: run on master - collect feature intersection across all clients
def reduce_feature_intersection (all_feat_lists: List [List [str]]) -> List [str]:
    """REDUCE: intersect feature names from all clients."""
    if not all_feat_lists:
        return []
    sets = [set (f) for f in all_feat_lists if f]
    common = sorted (set.intersection (*sets)) if sets else []
    print (f" [REDUCE] Shared feature dim: {len (common)}", flush = True)
    return common


def align_windows (X: np.ndarray, feat_names: List [str],
                  common_feats: List [str]) -> np.ndarray:
    """Select only common feature columns from a window array."""
    idx = [feat_names.index (f) for f in common_feats if f in feat_names]
    return X [:, :, idx]

# VTOL test set loader (master only)
def load_vtol_test (common_feats: List [str],
                   scaler: Optional [StandardScaler] = None
                   ) -> Tuple [np.ndarray, np.ndarray, StandardScaler]:
    """Load VTOL data, align to common feature space, return test split."""
    vtol_root = os.path.join (config.DATA_ROOT, config.VTOL_FOLDER)
    print (f"\n [VTOL] Loading test platform from {vtol_root}", flush = True)

    Xs, ys = [], []
    for cls_name, label in config.CLASS_MAP.items ():
        cls_dir = os.path.join (vtol_root, cls_name)
        if not os.path.isdir (cls_dir):
            print (f" [VTOL] skipping missing class: {cls_name}")
            continue
        df = _merge_class_folder (cls_dir)
        if df.empty:
            continue
        # Align to common features (pad missing with 0)
        aligned_cols = []
        for f in common_feats:
            if f in df.columns:
                aligned_cols.append (df [f])
            else:
                aligned_cols.append (pd.Series (np.zeros (len (df)), name = f))
        df_aligned = pd.concat (aligned_cols, axis = 1)
        df_aligned.columns = common_feats
        xw, yw = _make_windows (df_aligned, label,
                                config.WINDOW_LEN, config.WINDOW_STRIDE)
        Xs.append (xw); ys.append (yw)
        print (f" [VTOL] {cls_name}: {len (xw)} windows", flush = True)

    X = np.concatenate (Xs, axis = 0)
    y = np.concatenate (ys, axis = 0)

    # Flatten for scaler: (N, T, F) → fit on (N*T, F)
    N, T, F = X.shape
    if scaler is None:
        scaler = StandardScaler ()
        scaler.fit (X.reshape (-1, F))

    X_scaled = scaler.transform (X.reshape (-1, F)).reshape (N, T, F)
    return X_scaled, y, scaler

# Scale a client dataset using a pre-fit scaler
def scale_windows (X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    N, T, F = X.shape
    return scaler.transform (X.reshape (-1, F)).reshape (N, T, F)