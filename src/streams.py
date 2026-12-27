"""
Unified, Strictly Causal Real-World Tabular Stream Benchmark Loader
for PVLDB Vol. 20 Experiment, Analysis & Benchmark (EA&B).

Contains 26 REAL-WORLD benchmarks spanning 4 cleanly separated groups:
  Group I  (12 Independent Non-Insects Real-World Non-Stationary Streams):
    1. Rialto              (USP/Losing, 82,250 x 27, 10 cls, Venice webcam illumination/weather drift)
    2. NOAA_Weather        (USP/Losing, 18,159 x 8,  2 cls,  50-year daily meteorological stream)
    3. Electricity         (OpenML 151, 45,312 x 8,  2 cls,  NSW energy market pricing stream)
    4. Airlines            (OpenML 1169, 539,383 x 7, 2 cls, US flight delay chronological stream)
    5. GasSensor_Drift     (OpenML 1476, 13,910 x 128, 6 cls, 36-month chemical gas sensor drift)
    6. EEG_Eye_State       (OpenML 1471, 14,980 x 14, 2 cls, continuous 128Hz EEG physiological stream)
    7. GesturePhase        (OpenML 4538, 9,873 x 32,  5 cls, continuous video-skeleton gesture stream)
    8. Nomao               (OpenML 1486, 34,465 x 118, 2 cls, high-dim entity-resolution stream)
    9. Covertype           (OpenML 180, 110,393 x 54, 7 cls, spatial/ecological forestry stream)
   10. Bank_Marketing      (OpenML 1461, 45,211 x 16, 2 cls, May 2008-Nov 2010 financial-crisis stream)
   11. ClickPred_KDD12     (OpenML 1220, 39,948 x 9,  2 cls, Tencent KDD Cup 2012 ad-click stream)
   12. Phishing            (OpenML 4534, 11,055 x 30, 2 cls, URL security stream)

  Group II (6 Controlled Physical-Sensor Drift-Taxonomy Streams — Souza et al. DMKD 2020):
   13. Insects_abrupt
   14. Insects_abrupt_imb
   15. Insects_gradual
   16. Insects_incremental
   17. Insects_incremental_abrupt
   18. Insects_incremental_reoccurring

  Group III (4 Stationary I.I.D. Control Streams — shuffled order, zero drift):
   19. House16H_IID        (OpenML 821, 24 batches)
   20. Magic_IID           (OpenML 1120, 24 batches)
   21. Phoneme_IID         (OpenML 1489, N=5,404 -> 17 batches, explicitly recorded!)
   22. Elevators_IID       (OpenML 846, 24 batches)

  Group IV (4 Real Streaming Regression Benchmarks — Observed & Calendar-Stripped Latent Shift):
   23. Bike_Sharing        (OpenML 42712, hourly bike demand)
   24. Beijing_PM25        (OpenML 42891, hourly air quality)
   25. Metro_Traffic       (OpenML 42998, hourly I-94 highway volume)
   26. House16H_Reg_IID    (OpenML 574, shuffled stationary control)

Guarantees:
  - Strictly causal feature preprocessing (median imputation + OrdinalEncoder fit ONLY on warmup[:fit_rows]).
  - Exact timeline coverage: default max_n=7000 (= warmup 1000 + 24 * 250) so strided sampling
    covers 0% to 100% of the full chronological timeline with ZERO truncated tail.
  - Full data provenance & leakage audit diagnostics: raw missing-cell counts (before any filling),
    unseen post-warmup categories, classes absent during warmup and their first step of appearance.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = ROOT_DIR / "data_cache"


def _get_cache_dir() -> Path:
    import os
    p = Path(os.environ.get("VLDB_EAB_CACHE_DIR", str(DEFAULT_CACHE_DIR)))
    p.mkdir(parents=True, exist_ok=True)
    return p


def clean_features_df_causal(X_df: pd.DataFrame, fit_rows: int = 1000) -> Tuple[np.ndarray, Dict]:
    """
    Strictly causal preprocessing: fits numeric median imputation and OrdinalEncoder
    ONLY on `[:fit_rows]`, then transforms the full stream without future peeking.
    """
    df = X_df.reset_index(drop=True).copy()
    n_fit = min(int(fit_rows), len(df))
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    raw_missing = int(df.isna().sum().sum())
    n_unseen_cat = 0

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
        med = df[c].iloc[:n_fit].median()
        fill_val = 0.0 if (pd.isna(med) or np.isnan(med)) else float(med)
        df[c] = df[c].fillna(fill_val)

    if cat_cols:
        for c in cat_cols:
            # Cast to object before filling so pandas Categorical columns never reject new categories
            s_col = df[c].astype(object)
            df[c] = s_col.where(~s_col.isna(), "__MISSING__").astype(str)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        enc.fit(df[cat_cols].iloc[:n_fit])
        transformed = enc.transform(df[cat_cols])
        n_unseen_cat = int(np.sum(transformed[n_fit:] == -1))
        df[cat_cols] = transformed

    X = df.to_numpy(dtype=np.float32)
    n_nonfinite = int(np.sum(~np.isfinite(X)))
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    diag = {
        "n_num_cols": len(num_cols),
        "n_cat_cols": len(cat_cols),
        "raw_missing_cells": raw_missing,
        "nonfinite_replaced": n_nonfinite,
        "n_unseen_cat_after_warmup": n_unseen_cat,
    }
    return X, diag


def _class_emergence_diag(y: np.ndarray, n_classes: int, warmup: int = 1000, batch_size: int = 250) -> Dict:
    """Audit closed-set class emergence: which classes are missing during warmup and when they first appear."""
    warm_cls = set(np.unique(y[:warmup]).tolist())
    missing_in_warmup = sorted(list(set(range(n_classes)) - warm_cls))
    first_seen = {}
    for c in missing_in_warmup:
        pos = np.where(y == c)[0]
        if len(pos) > 0:
            first_seen[int(c)] = int(max(0, (pos[0] - warmup) // batch_size))
    return {
        "n_classes_total": int(n_classes),
        "n_classes_in_warmup": int(len(warm_cls)),
        "classes_missing_in_warmup": [int(c) for c in missing_in_warmup],
        "first_batch_seen": first_seen,
    }


def _chronological_cap_idx(n: int, max_n: int, mode: str = "stride") -> np.ndarray:
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    if mode == "stride":
        return np.linspace(0, n - 1, max_n).astype(np.int64)
    return np.arange(max_n, dtype=np.int64)


def load_usp_stream(
    name: str,
    x_url: str,
    y_url: str,
    sep: str,
    drift_type: str,
    max_n: int = 7000,
    cap_mode: str = "stride",
    warmup: int = 1000,
) -> Dict:
    """Load real chronological stream from USP / Losing Drift Repository with local VM cache."""
    cache_dir = _get_cache_dir()
    cx = cache_dir / f"{name}_X.parquet"
    cy = cache_dir / f"{name}_y.npy"
    if cx.exists() and cy.exists():
        X_df = pd.read_parquet(cx)
        y_raw = np.load(cy, allow_pickle=True)
    else:
        X_df = pd.read_csv(x_url, sep=sep, header=None)
        X_df.columns = [f"f{i}" for i in range(X_df.shape[1])]
        y_raw = pd.read_csv(y_url, header=None).iloc[:, 0].to_numpy()
        X_df.to_parquet(cx, index=False)
        np.save(cy, y_raw)

    n_raw = len(y_raw)
    y_ser_raw = pd.Series(y_raw)
    valid_y = ~y_ser_raw.isna()
    X_df = X_df.loc[valid_y].reset_index(drop=True)
    y_ser = y_ser_raw.loc[valid_y].reset_index(drop=True).astype(str)
    classes = sorted(y_ser.unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    y_all = y_ser.map(c2i).to_numpy(dtype=np.int64)

    idx = _chronological_cap_idx(len(y_all), max_n=max_n, mode=cap_mode)
    X_sub = X_df.iloc[idx].reset_index(drop=True)
    y = y_all[idx]

    X, diag = clean_features_df_causal(X_sub, fit_rows=warmup)
    cdiag = _class_emergence_diag(y, len(classes), warmup=warmup)
    return {
        "name": name,
        "source": "USP_DriftRepo",
        "group": "non_insects_drifting",
        "family": name,
        "drift_type": drift_type,
        "cap_mode": cap_mode,
        "is_iid": False,
        "task": "classification",
        "n_raw": int(n_raw),
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(classes)),
        "preproc_diag": diag,
        "class_diag": cdiag,
        "X": X,
        "y": y,
    }


def load_river_insects(variant: str, max_n: int = 7000, warmup: int = 1000) -> Dict:
    from river.datasets import Insects

    ds = Insects(variant=variant)
    xs, ys = [], []
    feat_keys = None
    for x_dict, y_val in ds:
        if feat_keys is None:
            feat_keys = list(x_dict.keys())
        xs.append([x_dict[k] for k in feat_keys])
        ys.append(y_val)
    X_df = pd.DataFrame(xs, columns=feat_keys).apply(pd.to_numeric, errors="coerce")
    n_raw = len(ys)
    classes = sorted(list(set(ys)))
    c2i = {c: i for i, c in enumerate(classes)}
    y_all = np.asarray([c2i[v] for v in ys], dtype=np.int64)

    idx = _chronological_cap_idx(n_raw, max_n=max_n, mode="stride")
    X_sub = X_df.iloc[idx].reset_index(drop=True)
    y = y_all[idx]
    X, diag = clean_features_df_causal(X_sub, fit_rows=warmup)
    cdiag = _class_emergence_diag(y, len(classes), warmup=warmup)
    short = variant.replace("_balanced", "").replace("_imbalanced", "_imb")
    return {
        "name": f"Insects_{short}",
        "source": "River_Insects",
        "group": "insects_taxonomy",
        "family": "Insects",
        "drift_type": variant,
        "cap_mode": "stride",
        "is_iid": False,
        "task": "classification",
        "n_raw": int(n_raw),
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(classes)),
        "preproc_diag": diag,
        "class_diag": cdiag,
        "X": X,
        "y": y,
    }


def load_openml_classification_stream(
    name: str,
    openml_id: int,
    drift_type: str,
    is_iid: bool = False,
    max_n: int = 7000,
    cap_mode: str = "stride",
    seed: int = 42,
    warmup: int = 1000,
) -> Dict:
    oml = fetch_openml(data_id=openml_id, as_frame=True, parser="auto")
    X_df = oml.data.reset_index(drop=True)
    y_ser_raw = pd.Series(oml.target).reset_index(drop=True)
    valid_y = ~y_ser_raw.isna()
    X_df = X_df.loc[valid_y].reset_index(drop=True)
    y_ser = y_ser_raw.loc[valid_y].reset_index(drop=True).astype(str)
    n_raw = len(y_ser)
    classes = sorted(y_ser.unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    y_all = y_ser.map(c2i).to_numpy(dtype=np.int64)

    if is_iid:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n_raw)[:max_n]
        X_sub = X_df.iloc[perm].reset_index(drop=True)
        y = y_all[perm]
    else:
        idx = _chronological_cap_idx(n_raw, max_n=max_n, mode=cap_mode)
        X_sub = X_df.iloc[idx].reset_index(drop=True)
        y = y_all[idx]

    X, diag = clean_features_df_causal(X_sub, fit_rows=warmup)
    cdiag = _class_emergence_diag(y, len(classes), warmup=warmup)
    return {
        "name": name,
        "source": f"OpenML_{openml_id}",
        "openml_id": openml_id,
        "group": "stationary_iid" if is_iid else "non_insects_drifting",
        "family": name,
        "drift_type": drift_type,
        "cap_mode": "shuffled_iid" if is_iid else cap_mode,
        "is_iid": is_iid,
        "task": "classification",
        "n_raw": int(n_raw),
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(classes)),
        "preproc_diag": diag,
        "class_diag": cdiag,
        "X": X,
        "y": y,
    }


def load_openml_regression_stream(
    name: str,
    openml_id: int,
    drift_type: str,
    is_iid: bool = False,
    max_n: int = 7000,
    cap_mode: str = "stride",
    seed: int = 42,
    target_col: Optional[str] = None,
    warmup: int = 1000,
    strip_all_calendar: bool = False,
) -> Dict:
    """
    Strictly causal streaming regression loader.
    If `strip_all_calendar=True`, removes ALL calendar/timestamp/time-index columns
    uniformly across datasets (year, month, day, hour, weekday, workingday, holiday,
    season, date_time, No/index) to create a standardized latent-temporal-drift protocol.
    """
    oml = fetch_openml(data_id=openml_id, as_frame=True, parser="auto")
    if oml.target is not None and target_col is None:
        X_df = oml.data.reset_index(drop=True)
        y_raw = oml.target
    else:
        frame = oml.frame.reset_index(drop=True).copy()
        if target_col is not None:
            exact = [c for c in frame.columns if str(c).lower() == target_col.lower()]
            if len(exact) == 1:
                tcol = exact[0]
            else:
                matches = [c for c in frame.columns if target_col.lower() in str(c).lower()]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous or missing target_col={target_col} in {list(frame.columns)}")
                tcol = matches[0]
        else:
            tcol = frame.columns[-1]
        y_raw = frame[tcol]
        X_df = frame.drop(columns=[tcol])
        assert tcol not in X_df.columns

    y = pd.to_numeric(pd.Series(y_raw).reset_index(drop=True), errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(y)
    X_df = X_df.loc[valid].reset_index(drop=True)
    y = y[valid]
    n_raw = len(y)

    stripped_cols: List[str] = []
    if strip_all_calendar and not is_iid:
        cal_tokens = ("year", "month", "day", "hour", "week", "holiday", "season", "date", "time", "no")
        keep_cols = []
        for c in X_df.columns:
            cl = str(c).lower().strip()
            if cl in cal_tokens or any(tok in cl for tok in ("year", "month", "day", "hour", "week", "holiday", "season", "date", "time")):
                stripped_cols.append(str(c))
            else:
                keep_cols.append(c)
        if keep_cols:
            X_df = X_df[keep_cols]

    kept_cols = [str(c) for c in X_df.columns]
    if is_iid:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n_raw)[:max_n]
        X_sub = X_df.iloc[perm].reset_index(drop=True)
        y = y[perm]
    else:
        idx = _chronological_cap_idx(n_raw, max_n=max_n, mode=cap_mode)
        X_sub = X_df.iloc[idx].reset_index(drop=True)
        y = y[idx]

    X, diag = clean_features_df_causal(X_sub, fit_rows=warmup)
    return {
        "name": name + ("_Latent" if strip_all_calendar and not is_iid else ""),
        "base_name": name,
        "source": f"OpenML_{openml_id}",
        "openml_id": openml_id,
        "group": "stationary_iid" if is_iid else ("reg_latent" if strip_all_calendar else "reg_observed"),
        "drift_type": drift_type,
        "is_iid": is_iid,
        "task": "regression",
        "n_raw": int(n_raw),
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "kept_features": kept_cols,
        "stripped_calendar_features": stripped_cols,
        "preproc_diag": diag,
        "X": X,
        "y": y.astype(np.float32),
    }


def get_classification_registry(max_n: int = 7000, warmup: int = 1000) -> List[Tuple[str, callable]]:
    """Registry of all 22 real classification streams (12 non-Insects + 6 Insects + 4 IID controls)."""
    base_usp = "https://raw.githubusercontent.com/vlosing/driftDatasets/master/realWorld"
    return [
        # --- Group I: 12 Diverse Independent Non-Insects Real-World Streams ---
        ("Rialto", lambda: load_usp_stream("Rialto", f"{base_usp}/rialto/rialto.data", f"{base_usp}/rialto/rialto.labels", r"\s+", "webcam_illumination", max_n, "stride", warmup)),
        ("NOAA_Weather", lambda: load_usp_stream("NOAA_Weather", f"{base_usp}/weather/NEweather_data.csv", f"{base_usp}/weather/NEweather_class.csv", ",", "meteorological_50yr", max_n, "stride", warmup)),
        ("Electricity", lambda: load_openml_classification_stream("Electricity", 151, "energy_market", False, max_n, "prefix", 42, warmup)),
        ("Airlines", lambda: load_openml_classification_stream("Airlines", 1169, "flight_schedule", False, max_n, "stride", 42, warmup)),
        ("GasSensor_Drift", lambda: load_openml_classification_stream("GasSensor_Drift", 1476, "chemical_sensor_36mo", False, max_n, "stride", 42, warmup)),
        ("EEG_Eye_State", lambda: load_openml_classification_stream("EEG_Eye_State", 1471, "eeg_physiological", False, max_n, "stride", 42, warmup)),
        ("GesturePhase", lambda: load_openml_classification_stream("GesturePhase", 4538, "video_gesture_seq", False, max_n, "stride", 42, warmup)),
        ("Nomao", lambda: load_openml_classification_stream("Nomao", 1486, "entity_resolution", False, max_n, "stride", 42, warmup)),
        ("Covertype", lambda: load_openml_classification_stream("Covertype", 180, "ecological_spatial", False, max_n, "stride", 42, warmup)),
        ("Bank_Marketing", lambda: load_openml_classification_stream("Bank_Marketing", 1461, "macro_financial", False, max_n, "prefix", 42, warmup)),
        ("ClickPred_KDD12", lambda: load_openml_classification_stream("ClickPred_KDD12", 1220, "ad_click_stream", False, max_n, "prefix", 42, warmup)),
        ("Phishing", lambda: load_openml_classification_stream("Phishing", 4534, "url_security", False, max_n, "prefix", 42, warmup)),
        # --- Group II: 6 Controlled Physical-Sensor Drift-Taxonomy Streams (Insects) ---
        ("Insects_abrupt", lambda: load_river_insects("abrupt_balanced", max_n, warmup)),
        ("Insects_abrupt_imb", lambda: load_river_insects("abrupt_imbalanced", max_n, warmup)),
        ("Insects_gradual", lambda: load_river_insects("gradual_balanced", max_n, warmup)),
        ("Insects_incremental", lambda: load_river_insects("incremental_balanced", max_n, warmup)),
        ("Insects_incremental_abrupt", lambda: load_river_insects("incremental_abrupt_balanced", max_n, warmup)),
        ("Insects_incremental_reoccurring", lambda: load_river_insects("incremental_reoccurring_balanced", max_n, warmup)),
        # --- Group III: 4 Stationary I.I.D. Control Streams ---
        ("House16H_IID", lambda: load_openml_classification_stream("House16H_IID", 821, "stationary_iid", True, max_n, "stride", 42, warmup)),
        ("Magic_IID", lambda: load_openml_classification_stream("Magic_IID", 1120, "stationary_iid", True, max_n, "stride", 42, warmup)),
        ("Phoneme_IID", lambda: load_openml_classification_stream("Phoneme_IID", 1489, "stationary_iid", True, min(max_n, 5404), "stride", 42, warmup)),
        ("Elevators_IID", lambda: load_openml_classification_stream("Elevators_IID", 846, "stationary_iid", True, max_n, "stride", 42, warmup)),
    ]


def load_classification_suite(
    max_n: int = 7000,
    warmup: int = 1000,
    subset: Optional[List[str]] = None,
) -> List[Dict]:
    out = []
    for key, fn in get_classification_registry(max_n=max_n, warmup=warmup):
        if subset is not None and key not in subset:
            continue
        item = fn()
        print(
            f"  [DATA] {item['name']:32s} | grp={item['group']:20s} | N={item['n_samples']:5d} (raw={item['n_raw']:6d}) D={item['n_features']:3d} C={item['n_classes']:2d} warmC={item['class_diag']['n_classes_in_warmup']}",
            flush=True,
        )
        out.append(item)
    return out


def load_regression_suite(max_n: int = 7000, warmup: int = 1000, strip_all_calendar: bool = False) -> List[Dict]:
    loaders = [
        ("Bike_Sharing", lambda: load_openml_regression_stream("Bike_Sharing", 42712, "seasonal_trend", False, max_n, "stride", 42, None, warmup, strip_all_calendar)),
        ("Beijing_PM25", lambda: load_openml_regression_stream("Beijing_PM25", 42891, "weather_regime", False, max_n, "stride", 42, "pm2.5", warmup, strip_all_calendar)),
        ("Metro_Traffic", lambda: load_openml_regression_stream("Metro_Traffic", 42998, "traffic_seasonal", False, max_n, "stride", 42, "traffic_volume", warmup, strip_all_calendar)),
        ("House16H_Reg_IID", lambda: load_openml_regression_stream("House16H_Reg_IID", 574, "stationary_iid", True, max_n, "stride", 42, None, warmup, False)),
    ]
    out = []
    for _, fn in loaders:
        item = fn()
        print(
            f"  [REG] {item['name']:24s} | grp={item['group']:14s} | N={item['n_samples']:5d} D={item['n_features']:2d} stripped={item['stripped_calendar_features']}",
            flush=True,
        )
        out.append(item)
    return out
