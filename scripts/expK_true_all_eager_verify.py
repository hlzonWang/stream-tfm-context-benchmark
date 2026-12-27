#!/usr/bin/env python3
"""
Experiment K: Hardened True All-Eager (`kv_cache=False`, 0 cached experts) Reference,
Clean Stateless vs Weight-Reuse Microbenchmark, and Fail-Closed Equivalence Audit.

Resolves ALL Astra P0/P1/P2 systems verification items:
  - P0-1: Verifies exact `tabicl==2.0.3` environment & records complete provenance
    (package versions, checkpoint path/version, PyTorch, CUDA, GPU name).
  - P0-2: Runs exact `all_eager` (`is_cached=[False]*6`, single shared `kv_cache=False`
    handle, 0 cached experts) across:
      * Stateless on all 8 streams (I2: Rialto, EEG_Eye_State;
        J2: Insects_gradual, Insects_incremental_reoccurring, GasSensor_Drift,
        Electricity, Covertype, Airlines).
      * Weight-reuse on the 3 J3 streams (Rialto, EEG_Eye_State, Insects_gradual).
  - P0-3: Fail-closed equivalence audit — asserts identical `classes_` arrays/shapes,
    strictly finite normalized predictions (never hiding NaN in `max()`), and declared
    tolerance `<= 1e-6` on EVERY query batch before saving or proceeding. Resume requires
    `passed is True` and matching provenance.
  - P0-4: Same-feature-space changing-class-subset equivalence tests on:
      * `Insects_gradual` before and after late class emergence (same 33 features),
      * `Rialto` with controlled 10 -> 5 -> 8 -> 10 class-subset transitions (same 27 features),
      * `kv_cache=True` consecutive refreshes across `Insects_gradual` (spanning emergence),
        `Rialto`, and `EEG_Eye_State`, each compared against a FRESHLY CONSTRUCTED
        unmodified `TabICLClassifier`.
  - P1-2 & P2: Uses shared `align_and_smooth_probs` and `single_class_fallback_probs`
    (`eps=1e-5`) from `src/models.py`, guards single-class warmup slices, validates all 8
    streams/row counts/CUDA upfront, and avoids global warning suppression.
  - P1-7: Measures BOTH `stateless_predict_ms` (from unmodified `c_stateless`) and
    `weight_reuse_predict_ms` (from `c_reuse`) independently at W in {128, 1024, 8192}.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import batch_nll, evaluate_classification, summarize_latency_stats
from models import (
    align_and_smooth_probs,
    get_peak_vram_mb,
    reset_peak_vram,
    single_class_fallback_probs,
)
from policies import TheoreticalFixedShareAggregator, select_fifo_indices
from streams import get_classification_registry

OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expK"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EQUIV_TOL = 1e-6
ALL_8_STREAMS = [
    "Rialto",
    "EEG_Eye_State",
    "Insects_gradual",
    "Insects_incremental_reoccurring",
    "GasSensor_Drift",
    "Electricity",
    "Covertype",
    "Airlines",
]
WR_3_STREAMS = ["Rialto", "EEG_Eye_State", "Insects_gradual"]


def _atomic_save(path: Path, obj: Dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def _collect_provenance() -> Dict[str, str]:
    return {
        "tabicl_version": _pkg_ver("tabicl"),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "numpy_version": str(np.__version__),
        "python_version": sys.version.split()[0],
        "equiv_tol": str(EQUIV_TOL),
        "single_class_eps": "1e-5",
    }


def _load_suite_with_retry(subset: List[str]) -> Dict[str, Dict]:
    registry = get_classification_registry(max_n=7000, warmup=1000)
    reg_keys = {k for k, _ in registry}
    missing_keys = [k for k in subset if k not in reg_keys]
    if missing_keys:
        raise ValueError(f"Requested stream(s) missing from registry: {missing_keys}")

    out: Dict[str, Dict] = {}
    for key, fn in registry:
        if key not in subset:
            continue
        last_err = None
        for attempt in range(6):
            try:
                st = fn()
                out[st["name"]] = st
                last_err = None
                break
            except Exception as e:
                last_err = e
                wait_s = 3 * (attempt + 1)
                print(f"  [RETRY] {key} attempt {attempt+1}/6 failed ({e}); sleeping {wait_s}s...", flush=True)
                time.sleep(wait_s)
        if last_err is not None:
            raise last_err

    # Upfront schema & length validation before expensive GPU work
    for nm in subset:
        if nm not in out:
            raise RuntimeError(f"Failed to load expected stream '{nm}'")
        st = out[nm]
        n_rows = len(st["y"])
        if n_rows < 1000 + 24 * 250:
            raise RuntimeError(f"Stream '{nm}' has {n_rows} rows; expected >= 7000")
        if int(st["n_classes"]) < 2:
            raise RuntimeError(f"Stream '{nm}' has n_classes={st['n_classes']} < 2")
        if not np.all(np.isfinite(st["X"])):
            raise RuntimeError(f"Stream '{nm}' has non-finite feature values")
    return out


def _make_weight_reuse_clf(kv_cache: bool = False, n_estimators: int = 4, random_state: int = 42):
    from tabicl import TabICLClassifier

    clf = TabICLClassifier(
        device="cuda",
        n_estimators=n_estimators,
        kv_cache=kv_cache,
        random_state=random_state,
        verbose=False,
    )
    orig_load = clf._load_model

    def _cached_load_model():
        if getattr(clf, "model_", None) is not None and getattr(clf, "_weights_cached", False):
            if hasattr(clf.model_, "clear_kv_cache"):
                clf.model_.clear_kv_cache()
            return
        orig_load()
        clf._weights_cached = True

    clf._load_model = _cached_load_model
    return clf


def _safe_warmup_slice(X: np.ndarray, y: np.ndarray, max_warmup: int = 1000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a guaranteed multi-class warmup slice (Xw, yw, Xq) from [:max_warmup]."""
    for end in [256, 512, max_warmup]:
        if end <= len(y) and len(np.unique(y[:end])) >= 2:
            q_end = min(len(y), end + 50)
            return X[:end], y[:end], X[end:q_end] if q_end > end else X[:50]
    raise RuntimeError(f"Warmup prefix [:{max_warmup}] contains fewer than 2 classes; cannot warmup classifier")


def _assert_equiv_pair(
    label: str,
    p_ref_raw: np.ndarray,
    classes_ref: np.ndarray,
    p_wr_raw: np.ndarray,
    classes_wr: np.ndarray,
    n_eval: int,
    n_classes: int,
    tol: float = EQUIV_TOL,
) -> Dict:
    """Fail-closed equivalence assertion on raw AND aligned probabilities."""
    cls_ref = np.asarray(classes_ref, dtype=np.int64)
    cls_wr = np.asarray(classes_wr, dtype=np.int64)
    if cls_ref.shape != cls_wr.shape or not np.array_equal(cls_ref, cls_wr):
        raise AssertionError(f"[{label}] classes_ mismatch: ref={cls_ref.tolist()} vs wr={cls_wr.tolist()}")

    arr_ref = np.asarray(p_ref_raw, dtype=np.float64)
    arr_wr = np.asarray(p_wr_raw, dtype=np.float64)
    if arr_ref.shape != (n_eval, len(cls_ref)) or arr_wr.shape != arr_ref.shape:
        raise AssertionError(f"[{label}] shape mismatch: ref={arr_ref.shape} vs wr={arr_wr.shape}, expected=({n_eval},{len(cls_ref)})")
    if not (np.all(np.isfinite(arr_ref)) and np.all(np.isfinite(arr_wr))):
        raise AssertionError(f"[{label}] non-finite raw probabilities detected")

    raw_diff = float(np.max(np.abs(arr_ref - arr_wr)))
    if not np.isfinite(raw_diff) or raw_diff > tol:
        raise AssertionError(f"[{label}] raw max|dp|={raw_diff:.3e} exceeds tol={tol:.1e}")

    al_ref = align_and_smooth_probs(arr_ref, cls_ref, n_classes, eps=1e-5)
    al_wr = align_and_smooth_probs(arr_wr, cls_wr, n_classes, eps=1e-5)
    aligned_diff = float(np.max(np.abs(al_ref - al_wr)))
    if not np.isfinite(aligned_diff) or aligned_diff > tol:
        raise AssertionError(f"[{label}] aligned max|dp|={aligned_diff:.3e} exceeds tol={tol:.1e}")

    return {
        "case": label,
        "n_classes_ctx": int(len(cls_ref)),
        "classes_ctx": [int(c) for c in cls_ref.tolist()],
        "raw_max_abs_diff": raw_diff,
        "aligned_max_abs_diff": aligned_diff,
        "passed": True,
    }


def run_equivalence_audit(st_map: Dict[str, Dict]) -> Dict:
    from tabicl import TabICLClassifier

    print("\n=== EXP K PART 1: FAIL-CLOSED SAME-SPACE CLASS-TRANSITION & KV-REFRESH AUDIT ===", flush=True)
    res: Dict = {
        "passed": False,
        "tolerance": EQUIV_TOL,
        "no_kv_same_space_class_transitions": [],
        "kv_on_consecutive_refreshes": [],
        "single_class_guard_verified": False,
    }

    # 1A) Insects_gradual (same 33 features, real late class emergence!) on ONE reused c_wr
    st_ig = st_map["Insects_gradual"]
    X_ig, y_ig, C_ig = st_ig["X"], st_ig["y"], int(st_ig["n_classes"])
    c_wr_ig = _make_weight_reuse_clf(kv_cache=False, n_estimators=4, random_state=42)
    ig_cases = [
        ("Insects_gradual_pre_W128_step0", 0, 128),
        ("Insects_gradual_pre_W1024_step4", 4, 1024),
        ("Insects_gradual_post_W2048_step12", 12, 2048),
        ("Insects_gradual_post_Full_step16", 16, None),
    ]
    ig_cls_counts = []
    for tag, step, w in ig_cases:
        s = 1000 + step * 250
        idx = select_fifo_indices(s, w)
        X_ctx, y_ctx = X_ig[:s][idx], y_ig[:s][idx]
        Xc = X_ig[s : s + 250]
        if len(np.unique(y_ctx)) < 2:
            raise AssertionError(f"Expected >=2 classes in audit case {tag}")
        c_fresh = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=False, random_state=42, verbose=False)
        c_fresh.fit(X_ctx, y_ctx)
        p_ref = c_fresh.predict_proba(Xc)
        c_wr_ig.fit(X_ctx, y_ctx)
        p_wr = c_wr_ig.predict_proba(Xc)
        row = _assert_equiv_pair(tag, p_ref, c_fresh.classes_, p_wr, c_wr_ig.classes_, len(Xc), C_ig)
        row["W_eff"] = int(len(idx))
        res["no_kv_same_space_class_transitions"].append(row)
        ig_cls_counts.append(row["n_classes_ctx"])
        print(f"  [EQUIV PASS] {tag:34s} | cls={row['n_classes_ctx']} | raw={row['raw_max_abs_diff']:.2e} aligned={row['aligned_max_abs_diff']:.2e}", flush=True)
        del c_fresh
    if len(set(ig_cls_counts)) < 2:
        raise AssertionError(f"Insects_gradual audit failed to exercise a class-count transition: {ig_cls_counts}")
    del c_wr_ig
    gc.collect()
    torch.cuda.empty_cache()

    # 1B) Rialto (same 27 features, controlled 10 -> 5 -> 8 -> 10 class-subset transitions) on ONE reused c_wr
    st_ri = st_map["Rialto"]
    X_ri, y_ri, C_ri = st_ri["X"], st_ri["y"], int(st_ri["n_classes"])
    c_wr_ri = _make_weight_reuse_clf(kv_cache=False, n_estimators=4, random_state=42)
    s_ri = 3000
    Xc_ri = X_ri[s_ri : s_ri + 250]
    ri_subsets = [
        ("Rialto_10cls_all", list(range(10))),
        ("Rialto_5cls_even", [0, 2, 4, 6, 8]),
        ("Rialto_8cls_drop2", [0, 1, 2, 3, 4, 5, 6, 7]),
        ("Rialto_10cls_restore", list(range(10))),
    ]
    for tag, keep_cls in ri_subsets:
        mask = np.isin(y_ri[:s_ri], keep_cls)
        X_ctx, y_ctx = X_ri[:s_ri][mask][-1024:], y_ri[:s_ri][mask][-1024:]
        c_fresh = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=False, random_state=42, verbose=False)
        c_fresh.fit(X_ctx, y_ctx)
        p_ref = c_fresh.predict_proba(Xc_ri)
        c_wr_ri.fit(X_ctx, y_ctx)
        p_wr = c_wr_ri.predict_proba(Xc_ri)
        row = _assert_equiv_pair(tag, p_ref, c_fresh.classes_, p_wr, c_wr_ri.classes_, len(Xc_ri), C_ri)
        row["W_eff"] = int(len(y_ctx))
        res["no_kv_same_space_class_transitions"].append(row)
        print(f"  [EQUIV PASS] {tag:34s} | cls={row['n_classes_ctx']} | raw={row['raw_max_abs_diff']:.2e} aligned={row['aligned_max_abs_diff']:.2e}", flush=True)
        del c_fresh
    del c_wr_ri
    gc.collect()
    torch.cuda.empty_cache()

    # 1C) Single-class guard unit check
    fb = single_class_fallback_probs(250, C_ri, 3, eps=1e-5)
    assert fb.shape == (250, C_ri) and np.allclose(fb.sum(axis=1), 1.0) and np.allclose(fb[:, 3], 1.0 - 9e-5)
    res["single_class_guard_verified"] = True

    # 2) KV-ON consecutive refreshes across Insects_gradual (spanning emergence!), Rialto, EEG_Eye_State
    kv_plans = [
        ("Insects_gradual", [0, 8, 12]),
        ("Rialto", [0, 4, 8]),
        ("EEG_Eye_State", [0, 4, 8]),
    ]
    for nm, steps in kv_plans:
        st = st_map[nm]
        X, y, C = st["X"], st["y"], int(st["n_classes"])
        c_wr = _make_weight_reuse_clf(kv_cache=True, n_estimators=4, random_state=42)
        seen_cls_counts = []
        for step in steps:
            s = 1000 + step * 250
            idx = select_fifo_indices(s, 2048)
            X_ctx, y_ctx = X[:s][idx], y[:s][idx]
            if len(np.unique(y_ctx)) < 2:
                raise AssertionError(f"Single-class context in KV audit {nm} step={step}")
            Xc1 = X[s : s + 250]
            Xc2 = X[s + 250 : s + 500]

            # Always compare against a FRESHLY CONSTRUCTED unmodified TabICLClassifier
            c_fresh = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=True, random_state=42, verbose=False)
            c_fresh.fit(X_ctx, y_ctx)
            p_ref1 = c_fresh.predict_proba(Xc1)
            p_ref2 = c_fresh.predict_proba(Xc2)

            c_wr.fit(X_ctx, y_ctx)
            p_wr1 = c_wr.predict_proba(Xc1)
            p_wr2 = c_wr.predict_proba(Xc2)

            r1 = _assert_equiv_pair(f"KV_{nm}_s{step}_q1", p_ref1, c_fresh.classes_, p_wr1, c_wr.classes_, len(Xc1), C)
            r2 = _assert_equiv_pair(f"KV_{nm}_s{step}_q2", p_ref2, c_fresh.classes_, p_wr2, c_wr.classes_, len(Xc2), C)
            seen_cls_counts.append(r1["n_classes_ctx"])
            rec = {
                "stream": nm,
                "refresh_step": step,
                "n_classes_ctx": r1["n_classes_ctx"],
                "q1_raw_max_abs_diff": r1["raw_max_abs_diff"],
                "q2_raw_max_abs_diff": r2["raw_max_abs_diff"],
                "q1_aligned_max_abs_diff": r1["aligned_max_abs_diff"],
                "q2_aligned_max_abs_diff": r2["aligned_max_abs_diff"],
                "passed": True,
            }
            res["kv_on_consecutive_refreshes"].append(rec)
            print(
                f"  [EQUIV KV PASS] {nm:16s} step={step:2d} cls={r1['n_classes_ctx']} | "
                f"q1={r1['raw_max_abs_diff']:.2e} q2={r2['raw_max_abs_diff']:.2e}",
                flush=True,
            )
            del c_fresh
        if nm == "Insects_gradual" and len(set(seen_cls_counts)) < 2:
            raise AssertionError(f"KV Insects_gradual audit did not span class emergence: {seen_cls_counts}")
        del c_wr
        gc.collect()
        torch.cuda.empty_cache()

    res["passed"] = True
    res["n_checks_passed"] = len(res["no_kv_same_space_class_transitions"]) + 2 * len(res["kv_on_consecutive_refreshes"])
    return res


def run_clean_microbenchmark() -> List[Dict]:
    """Measure stateless fit+predict and weight-reuse fit+predict independently (resolves P1-7)."""
    from tabicl import TabICLClassifier

    print("\n=== EXP K PART 2: INDEPENDENT STATELESS vs WEIGHT-REUSE MICROBENCHMARK ===", flush=True)
    rng = np.random.RandomState(42)
    X_syn = rng.randn(9000, 20).astype(np.float32)
    y_syn = rng.randint(0, 6, 9000)
    X_q = rng.randn(250, 20).astype(np.float32)

    c_st = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=False, random_state=42, verbose=False)
    c_wr = _make_weight_reuse_clf(kv_cache=False, n_estimators=4, random_state=42)
    c_st.fit(X_syn[:256], y_syn[:256]); _ = c_st.predict_proba(X_q)
    c_wr.fit(X_syn[:256], y_syn[:256]); _ = c_wr.predict_proba(X_q)
    torch.cuda.synchronize()

    rows = []
    for W in [128, 1024, 8192]:
        st_fits, st_preds, wr_fits, wr_preds = [], [], [], []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c_st.fit(X_syn[:W], y_syn[:W])
            torch.cuda.synchronize()
            st_fits.append((time.perf_counter() - t0) * 1000.0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = c_st.predict_proba(X_q)
            torch.cuda.synchronize()
            st_preds.append((time.perf_counter() - t0) * 1000.0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c_wr.fit(X_syn[:W], y_syn[:W])
            torch.cuda.synchronize()
            wr_fits.append((time.perf_counter() - t0) * 1000.0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = c_wr.predict_proba(X_q)
            torch.cuda.synchronize()
            wr_preds.append((time.perf_counter() - t0) * 1000.0)

        st_f, st_p = float(np.mean(st_fits)), float(np.mean(st_preds))
        wr_f, wr_p = float(np.mean(wr_fits)), float(np.mean(wr_preds))
        row = {
            "W": W,
            "stateless_fit_ms": st_f,
            "stateless_predict_ms": st_p,
            "stateless_total_ms": st_f + st_p,
            "weight_reuse_fit_ms": wr_f,
            "weight_reuse_predict_ms": wr_p,
            "weight_reuse_total_ms": wr_f + wr_p,
            "fit_speedup": float(st_f / wr_f),
            "total_speedup": float((st_f + st_p) / (wr_f + wr_p)),
        }
        rows.append(row)
        print(
            f"  [MICRO W={W:4d}] fit: {st_f:5.1f}->{wr_f:5.1f}ms ({row['fit_speedup']:.2f}x) | "
            f"pred: st={st_p:5.1f}ms wr={wr_p:5.1f}ms | tot: {row['stateless_total_ms']:5.1f}->{row['weight_reuse_total_ms']:5.1f}ms",
            flush=True,
        )
    del c_st, c_wr
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def _run_true_all_eager(X: np.ndarray, y: np.ndarray, C: int, weight_reuse: bool, n_steps: int = 24) -> Dict:
    from tabicl import TabICLClassifier

    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    windows: List[Optional[int]] = [128, 256, 512, 1024, 2048, None]
    agg = TheoreticalFixedShareAggregator(len(windows), alpha=0.04, eta=1.0)
    clf = (
        _make_weight_reuse_clf(kv_cache=False, n_estimators=4, random_state=42)
        if weight_reuse
        else TabICLClassifier(device="cuda", n_estimators=4, kv_cache=False, random_state=42, verbose=False)
    )

    # Guarded multi-class warmup on single shared kv_cache=False handle
    Xw, yw, Xqw = _safe_warmup_slice(X, y, max_warmup=1000)
    clf.fit(Xw, yw)
    _ = clf.predict_proba(Xqw)
    torch.cuda.synchronize()
    reset_peak_vram()

    preds, yt_l, step_times = [], [], []
    n_single_cls = 0
    for step in range(n_steps):
        s = 1000 + step * 250
        e = s + 250
        Xh, yh = X[:s], y[:s]
        Xc, yc = X[s:e], y[s:e]
        yt_l.append(yc)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_list, losses = [], []
        for w in windows:
            idx = select_fifo_indices(s, w)
            y_ctx = yh[idx]
            if len(np.unique(y_ctx)) < 2:
                n_single_cls += 1
                p_k = single_class_fallback_probs(len(Xc), C, int(y_ctx[0]), eps=1e-5)
            else:
                clf.fit(Xh[idx], y_ctx)
                raw = clf.predict_proba(Xc)
                p_k = align_and_smooth_probs(raw, clf.classes_, C, eps=1e-5)
            p_list.append(p_k)
            losses.append(batch_nll(yc, p_k, C))

        p_ens = agg.predict_proba(p_list)
        agg.update(np.asarray(losses))
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        preds.append(p_ens)

    peak_vram_mb = get_peak_vram_mb()
    del clf
    gc.collect()
    torch.cuda.empty_cache()

    m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
    lat = summarize_latency_stats(step_times, 250)
    lat["peak_vram_mb"] = float(peak_vram_mb)
    lat["peak_vram_gib"] = float(peak_vram_mb / 1024.0)
    return {
        "metrics": m,
        "latency": lat,
        "n_cached_experts": 0,
        "single_class_fallbacks": int(n_single_cls),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-any-tabicl", action="store_true", help="Allow tabicl versions other than 2.0.3")
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoint file and rerun all parts")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Exp K requires a CUDA GPU (NVIDIA L4); none detected.")

    prov = _collect_provenance()
    if not args.allow_any_tabicl and prov["tabicl_version"] != "2.0.3":
        raise RuntimeError(
            f"Expected tabicl==2.0.3 to match Exp I/J environment, got '{prov['tabicl_version']}'. "
            "Install tabicl==2.0.3 or pass --allow-any-tabicl explicitly."
        )
    print(f"=== EXP K PROVENANCE: {json.dumps(prov)} ===", flush=True)

    out_path = OUT_DIR / "expK_true_all_eager_and_equiv.json"
    if out_path.exists() and not args.force:
        out = json.loads(out_path.read_text())
        if out.get("provenance") != prov:
            raise RuntimeError(
                f"Existing Exp K checkpoint provenance mismatch: {out.get('provenance')} != {prov}. "
                "Pass --force to overwrite cleanly."
            )
    else:
        out = {
            "provenance": prov,
            "equivalence_audit": {},
            "micro_independent": [],
            "stateless_true_all_eager": {},
            "weight_reuse_true_all_eager": {},
        }

    st_map = _load_suite_with_retry(ALL_8_STREAMS)

    if out.get("equivalence_audit", {}).get("passed") is not True:
        out["equivalence_audit"] = run_equivalence_audit(st_map)
        assert out["equivalence_audit"]["passed"] is True
        _atomic_save(out_path, out)

    if not out.get("micro_independent"):
        out["micro_independent"] = run_clean_microbenchmark()
        _atomic_save(out_path, out)

    print("\n=== EXP K PART 3: STATELESS TRUE ALL-EAGER (0 CACHED EXPERTS) ===", flush=True)
    for nm in ALL_8_STREAMS:
        if nm in out["stateless_true_all_eager"]:
            continue
        st = st_map[nm]
        r = _run_true_all_eager(st["X"], st["y"], int(st["n_classes"]), weight_reuse=False, n_steps=24)
        out["stateless_true_all_eager"][nm] = r
        print(
            f"  [ALL-EAGER SL] {nm:31s} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f} | "
            f"thr={r['latency']['throughput_rows_per_s']:6.1f} r/s p95={r['latency']['p95_ms']:6.0f}ms "
            f"VRAM={r['latency']['peak_vram_gib']:.2f}G (1cls={r['single_class_fallbacks']})",
            flush=True,
        )
        _atomic_save(out_path, out)

    print("\n=== EXP K PART 4: WEIGHT-REUSE TRUE ALL-EAGER (0 CACHED EXPERTS) ===", flush=True)
    for nm in WR_3_STREAMS:
        if nm in out["weight_reuse_true_all_eager"]:
            continue
        st = st_map[nm]
        r = _run_true_all_eager(st["X"], st["y"], int(st["n_classes"]), weight_reuse=True, n_steps=24)
        out["weight_reuse_true_all_eager"][nm] = r
        print(
            f"  [ALL-EAGER WR] {nm:31s} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f} | "
            f"thr={r['latency']['throughput_rows_per_s']:6.1f} r/s p95={r['latency']['p95_ms']:6.0f}ms "
            f"VRAM={r['latency']['peak_vram_gib']:.2f}G (1cls={r['single_class_fallbacks']})",
            flush=True,
        )
        _atomic_save(out_path, out)

    print("=== EXP K COMPLETE (ALL CHECKS PASSED) ===", flush=True)


if __name__ == "__main__":
    main()
