#!/usr/bin/env python3
"""
Experiment J: Final PVLDB Vol. 20 EA&B Hardening Suite (Resolving M1, M3, M6).

Three self-contained, checkpointed parts (~12-15 min on NVIDIA L4):
  1. `cure_orig` (Critical M1):
     - Exact Lee et al. (2026) Eq. (8) fixed-threshold CURE-Original across ALL 22 streams:
         * `CURE_Original_tau03` (raw Shannon entropy tau=0.3, 256+768, c_max/centroid eviction)
         * `CURE_Original_norm05` (normalized entropy tau_norm=0.5, 256+768, scale-free across C)
     - Capacity-matched `DualFIFO_256_768` across ALL 22 streams (identical 256+768 split as CURE).
     - Threshold sensitivity sweep on 4 diverse streams (`Rialto`, `Electricity`, `EEG_Eye_State`,
       `Insects_abrupt`) over raw tau in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5} and norm tau in {0.2, 0.4, 0.6, 0.8}.
  2. `diffkv_heldout` (Major M3):
     - Frozen `DiffKV (W_cut=1024, R=4)` (selected strictly on Rialto/EEG in Exp I2) validated on
       6 completely held-out streams: `Insects_gradual`, `Insects_incremental_reoccurring`,
       `GasSensor_Drift`, `Electricity`, `Covertype`, `Airlines` vs `eager_R1` and clean `unif_clean_R4`.
     - Logs Acc, NLL, ECE, mean/p50/p95/p99 latency (ms), throughput (r/s), speedup, and peak VRAM (GiB).
  3. `weight_reuse` (Major M6):
     - Clean GPU weight-reuse patch skipping redundant `TabICL.__init__` + `load_tensor` on repeated `fit()`
       calls (verified bitwise/near-identical predictions max|dp| <= 1e-5 vs stateless `fit()`).
     - Microbenchmark at W in {128, 1024, 8192} comparing stateless vs weight-reuse `fit()` latency.
     - 4-way end-to-end systems benchmark on `Rialto`, `EEG_Eye_State`, and `Insects_gradual`:
         (a) `stateless_eager`, (b) `weight_reuse_eager`,
         (c) `weight_reuse_unif_R4`, (d) `weight_reuse_diffkv_1024_R4`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import batch_nll, evaluate_classification, summarize_latency_stats
from models import (
    align_and_smooth_probs,
    build_tfm_classifier,
    get_peak_vram_mb,
    reset_peak_vram,
    single_class_fallback_probs,
    timed_tfm_predict_proba,
)
from policies import (
    FaithfulCUREPolicy,
    TheoreticalFixedShareAggregator,
    select_dualfifo_indices,
    select_fifo_indices,
)
from streams import get_classification_registry, load_classification_suite

warnings.filterwarnings("ignore")

OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expJ"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_suite_with_retry(max_n: int = 7000, warmup: int = 1000, subset: Optional[List[str]] = None) -> List[Dict]:
    out = []
    for key, fn in get_classification_registry(max_n=max_n, warmup=warmup):
        if subset is not None and key not in subset:
            continue
        last_err = None
        for attempt in range(6):
            try:
                out.append(fn())
                last_err = None
                break
            except Exception as e:
                last_err = e
                wait_s = 3 * (attempt + 1)
                print(f"  [RETRY] {key} attempt {attempt+1}/6 failed ({e}); sleeping {wait_s}s...", flush=True)
                time.sleep(wait_s)
        if last_err is not None:
            raise last_err
    return out


def _atomic_save(path: Path, obj: Dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _norm_probs_exact(raw: np.ndarray, classes_, n_classes: int) -> np.ndarray:
    return align_and_smooth_probs(raw, classes_, n_classes, eps=1e-5)


# ---------------------------------------------------------------------------
# Weight-Reuse Wrapper for TabICLClassifier (eliminates redundant __init__/load)
# ---------------------------------------------------------------------------

def _make_weight_reuse_clf(kv_cache: bool = False, n_estimators: int = 4, random_state: int = 42):
    """
    Create a TabICLClassifier that loads its pretrained model weights onto GPU ONCE
    and skips redundant model re-instantiation / disk tensor reload on subsequent fit() calls,
    while executing the exact same preprocessing, ensemble setup, and optional KV-cache build.
    """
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
            # Preserve GPU weights; reset only per-fit KV cache state if present
            if hasattr(clf.model_, "clear_kv_cache"):
                clf.model_.clear_kv_cache()
            return
        orig_load()
        clf._weights_cached = True

    clf._load_model = _cached_load_model
    return clf


# ---------------------------------------------------------------------------
# PART 1: Exact Lee et al. (2026) Eq. (8) CURE-Original + Capacity-Matched DualFIFO
# ---------------------------------------------------------------------------

def _eval_cure_policy(clf, X: np.ndarray, y: np.ndarray, C: int, n_steps: int, tau: float, norm_ent: bool) -> Dict:
    pol = FaithfulCUREPolicy(budget=1024, recent_keep=256, entropy_threshold=tau, normalize_entropy=norm_ent)
    pol.init_warmup(X[:1000], y[:1000])
    preds, yt_l = [], []
    for step in range(n_steps):
        s = 1000 + step * 250
        e = s + 250
        Xh, yh, Xc, yc = X[:s], y[:s], X[s:e], y[s:e]
        idx = pol.get_context_indices(s)
        pr, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
        preds.append(pr)
        yt_l.append(yc)
        pol.update(X[:e], y[:e], s, e, pr)
    m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
    return {
        "metrics": m,
        "mean_admission_rate": float(np.mean(pol.admission_rates)) if pol.admission_rates else 0.0,
        "max_dups": int(max(pol.duplicate_counts)) if pol.duplicate_counts else 0,
        "mean_unique_rows": float(np.mean(pol.unique_row_counts)) if pol.unique_row_counts else 0.0,
    }


def _eval_dualfifo_256_768(clf, X: np.ndarray, y: np.ndarray, C: int, n_steps: int) -> Dict:
    preds, yt_l = [], []
    for step in range(n_steps):
        s = 1000 + step * 250
        e = s + 250
        Xh, yh, Xc, yc = X[:s], y[:s], X[s:e], y[s:e]
        idx = select_dualfifo_indices(yh, budget=1024, short_frac=0.25)
        pr, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
        preds.append(pr)
        yt_l.append(yc)
    m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
    return {"metrics": m}


def run_cure_orig():
    print("\n=== EXP J PART 1: EXACT LEE ET AL. EQ. (8) CURE-ORIGINAL + DUALFIFO (256+768) ===", flush=True)
    out_path = OUT_DIR / "expJ_part1_cure_original_and_dualfifo256.json"
    out: Dict = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {
            "cure_original_tau03_22_streams": {},
            "cure_original_norm05_22_streams": {},
            "dualfifo_256_768_22_streams": {},
            "tau_sensitivity_4_streams": {},
        }
    )

    if (
        len(out["cure_original_tau03_22_streams"]) >= 22
        and len(out["cure_original_norm05_22_streams"]) >= 22
        and len(out["dualfifo_256_768_22_streams"]) >= 22
        and len(out["tau_sensitivity_4_streams"]) >= 4
    ):
        print("  [SKIP] Part 1 already 100% checkpointed.", flush=True)
        return
    streams = _load_suite_with_retry(max_n=7000, warmup=1000)
    # Use weight-reuse clf for fast identical evaluation (verified in Part 3; verify once here!)
    clf_stateless, _ = build_tfm_classifier("tabiclv2", n_estimators=4)
    clf_fast = _make_weight_reuse_clf(kv_cache=False, n_estimators=4, random_state=42)
    # Quick equivalence sanity check on first stream warmup
    X0, y0, C0 = streams[0]["X"], streams[0]["y"], streams[0]["n_classes"]
    p_a, _ = timed_tfm_predict_proba(clf_stateless, X0[:512], y0[:512], X0[1000:1100], C0, sync_cuda=True)
    p_b1, _ = timed_tfm_predict_proba(clf_fast, X0[:512], y0[:512], X0[1000:1100], C0, sync_cuda=True)
    p_b2, _ = timed_tfm_predict_proba(clf_fast, X0[:512], y0[:512], X0[1000:1100], C0, sync_cuda=True)
    max_diff = float(max(np.max(np.abs(p_a - p_b1)), np.max(np.abs(p_a - p_b2))))
    print(f"  [SANITY] Stateless vs Weight-Reuse max|dp| = {max_diff:.2e}", flush=True)
    use_clf = clf_fast if max_diff < 1e-4 else clf_stateless
    if use_clf is clf_fast:
        del clf_stateless
    else:
        del clf_fast
    gc.collect()
    torch.cuda.empty_cache()

    for st in streams:
        nm = st["name"]
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = (len(y) - 1000) // 250

        if nm not in out["cure_original_tau03_22_streams"]:
            r = _eval_cure_policy(use_clf, X, y, C, n_steps, tau=0.3, norm_ent=False)
            r["group"] = st["group"]
            r["is_iid"] = st["is_iid"]
            out["cure_original_tau03_22_streams"][nm] = r
            print(
                f"  [CURE-ORIG t=0.3] {nm:32s} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f} admit={r['mean_admission_rate']:.2f}",
                flush=True,
            )

        if nm not in out["cure_original_norm05_22_streams"]:
            r = _eval_cure_policy(use_clf, X, y, C, n_steps, tau=0.5, norm_ent=True)
            r["group"] = st["group"]
            r["is_iid"] = st["is_iid"]
            out["cure_original_norm05_22_streams"][nm] = r
            print(
                f"  [CURE-NORM t=0.5] {nm:32s} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f} admit={r['mean_admission_rate']:.2f}",
                flush=True,
            )

        if nm not in out["dualfifo_256_768_22_streams"]:
            r = _eval_dualfifo_256_768(use_clf, X, y, C, n_steps)
            r["group"] = st["group"]
            r["is_iid"] = st["is_iid"]
            out["dualfifo_256_768_22_streams"][nm] = r
            print(
                f"  [DUALFIFO 256+768] {nm:31s} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f}",
                flush=True,
            )
        _atomic_save(out_path, out)

    # Threshold sensitivity sweep on 4 diverse streams
    st_map = {s["name"]: s for s in streams}
    for nm in ["Rialto", "Electricity", "EEG_Eye_State", "Insects_abrupt"]:
        if nm in out["tau_sensitivity_4_streams"]:
            continue
        st = st_map[nm]
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = (len(y) - 1000) // 250
        sw = {"raw_tau": {}, "norm_tau": {}}
        for t in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
            r = _eval_cure_policy(use_clf, X, y, C, n_steps, tau=t, norm_ent=False)
            sw["raw_tau"][str(t)] = r
            print(f"  [CURE-SWEEP raw] {nm:15s} tau={t:.1f} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f} admit={r['mean_admission_rate']:.2f}", flush=True)
        for tn in [0.2, 0.4, 0.6, 0.8]:
            r = _eval_cure_policy(use_clf, X, y, C, n_steps, tau=tn, norm_ent=True)
            sw["norm_tau"][str(tn)] = r
            print(f"  [CURE-SWEEP nrm] {nm:15s} tau={tn:.1f} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f} admit={r['mean_admission_rate']:.2f}", flush=True)
        out["tau_sensitivity_4_streams"][nm] = sw
        _atomic_save(out_path, out)

    del use_clf
    gc.collect()
    torch.cuda.empty_cache()
    print("=== EXP J PART 1 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# Shared Multi-Horizon KV Runner (Clean: zero unused eager handle!)
# ---------------------------------------------------------------------------

def _run_mh_kv(
    X: np.ndarray,
    y: np.ndarray,
    C: int,
    windows: List[Optional[int]],
    w_cut: int,
    R: int,
    weight_reuse: bool = False,
    n_steps: int = 24,
) -> Dict:
    from tabicl import TabICLClassifier

    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    def _build(kv: bool):
        if weight_reuse:
            return _make_weight_reuse_clf(kv_cache=kv, n_estimators=4, random_state=42)
        return TabICLClassifier(device="cuda", n_estimators=4, kv_cache=kv, random_state=42, verbose=False)

    K = len(windows)
    agg = TheoreticalFixedShareAggregator(K, alpha=0.04, eta=1.0)

    is_cached = [False] * K if R == 1 else [(w is None) or (w > w_cut) for w in windows]
    needs_eager = any(not c for c in is_cached)
    shared_eager = _build(False) if needs_eager else None
    expert_clfs: Dict[int, TabICLClassifier] = {}
    for k, cached in enumerate(is_cached):
        if cached:
            expert_clfs[k] = _build(True)

    # Warmup active handles cleanly (for weight_reuse, loads weights once onto GPU before timed loop)
    if shared_eager is not None:
        shared_eager.fit(X[:256], y[:256])
        _ = shared_eager.predict_proba(X[256:306])
    for c_k in expert_clfs.values():
        c_k.fit(X[:256], y[:256])
        _ = c_k.predict_proba(X[256:306])
    torch.cuda.synchronize()
    reset_peak_vram()

    preds, yt_l, step_times = [], [], []
    for step in range(n_steps):
        s = 1000 + step * 250
        e = s + 250
        Xh, yh = X[:s], y[:s]
        Xc, yc = X[s:e], y[s:e]
        yt_l.append(yc)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_list, losses = [], []
        for k, w in enumerate(windows):
            idx = select_fifo_indices(s, w)
            if is_cached[k]:
                c_k = expert_clfs[k]
                if step % R == 0:
                    y_ctx = yh[idx]
                    if len(np.unique(y_ctx)) < 2:
                        c_k._single_class = int(y_ctx[0])
                    else:
                        c_k._single_class = None
                        c_k.fit(Xh[idx], y_ctx)
                if getattr(c_k, "_single_class", None) is not None:
                    p_k = single_class_fallback_probs(len(Xc), C, int(c_k._single_class), eps=1e-5)
                else:
                    raw = c_k.predict_proba(Xc)
                    p_k = align_and_smooth_probs(raw, c_k.classes_, C, eps=1e-5)
            else:
                y_ctx = yh[idx]
                if len(np.unique(y_ctx)) < 2:
                    p_k = single_class_fallback_probs(len(Xc), C, int(y_ctx[0]), eps=1e-5)
                else:
                    shared_eager.fit(Xh[idx], y_ctx)
                    raw = shared_eager.predict_proba(Xc)
                    p_k = align_and_smooth_probs(raw, shared_eager.classes_, C, eps=1e-5)
            p_list.append(p_k)
            losses.append(batch_nll(yc, p_k, C))

        p_ens = agg.predict_proba(p_list)
        agg.update(np.asarray(losses))
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        preds.append(p_ens)

    peak_vram_mb = get_peak_vram_mb()
    del shared_eager, expert_clfs
    gc.collect()
    torch.cuda.empty_cache()

    m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
    lat = summarize_latency_stats(step_times, 250)
    lat["peak_vram_mb"] = float(peak_vram_mb)
    return {"metrics": m, "latency": lat, "n_cached_experts": int(sum(is_cached))}


# ---------------------------------------------------------------------------
# PART 2: Frozen DiffKV (W_cut=1024, R=4) Held-Out Validation on 6 Unseen Streams
# ---------------------------------------------------------------------------

def run_diffkv_heldout():
    print("\n=== EXP J PART 2: FROZEN DiffKV (W_cut=1024, R=4) HELD-OUT 6-STREAM VALIDATION ===", flush=True)
    out_path = OUT_DIR / "expJ_part2_diffkv_heldout6.json"
    out: Dict = json.loads(out_path.read_text()) if out_path.exists() else {"streams": {}}

    heldout_names = [
        "Insects_gradual",
        "Insects_incremental_reoccurring",
        "GasSensor_Drift",
        "Electricity",
        "Covertype",
        "Airlines",
    ]
    st_map = {s["name"]: s for s in _load_suite_with_retry(max_n=7000, warmup=1000, subset=heldout_names)}
    mh6_wins: List[Optional[int]] = [128, 256, 512, 1024, 2048, None]

    for nm in heldout_names:
        if nm in out["streams"] and len(out["streams"][nm]) == 3:
            continue
        st = st_map[nm]
        X, y, C = st["X"], st["y"], st["n_classes"]
        res = out["streams"].get(nm, {})
        cfgs = [
            ("eager_R1", 10**9, 1),
            ("unif_clean_R4", 0, 4),
            ("diffkv_1024_R4", 1024, 4),
        ]
        for cname, wc, R in cfgs:
            if cname in res:
                continue
            r = _run_mh_kv(X, y, C, mh6_wins, w_cut=wc, R=R, weight_reuse=False, n_steps=24)
            res[cname] = r
            print(
                f"  [HELDOUT-6] {nm:31s} {cname:15s} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f} | "
                f"thr={r['latency']['throughput_rows_per_s']:6.1f} r/s p95={r['latency']['p95_ms']:6.0f}ms VRAM={r['latency']['peak_vram_mb']/1024:.2f}G",
                flush=True,
            )
            out["streams"][nm] = res
            _atomic_save(out_path, out)

    print("=== EXP J PART 2 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# PART 3: Weight-Reuse fit() Microbenchmark + Residual DiffKV Speedup
# ---------------------------------------------------------------------------

def run_weight_reuse():
    print("\n=== EXP J PART 3: WEIGHT-REUSE fit() MICROBENCHMARK + RESIDUAL DiffKV SPEEDUP ===", flush=True)
    out_path = OUT_DIR / "expJ_part3_weight_reuse_systems.json"
    out: Dict = json.loads(out_path.read_text()) if out_path.exists() else {"micro": [], "streams": {}}

    from tabicl import TabICLClassifier

    # 3A: Microbenchmark stateless vs weight-reuse fit() at W in {128, 1024, 8192}
    if not out["micro"]:
        rng = np.random.RandomState(42)
        X_syn = rng.randn(9000, 20).astype(np.float32)
        y_syn = rng.randint(0, 6, 9000)
        X_q = rng.randn(250, 20).astype(np.float32)

        c_stateless = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=False, random_state=42, verbose=False)
        c_reuse = _make_weight_reuse_clf(kv_cache=False, n_estimators=4, random_state=42)
        # Warmup both
        c_stateless.fit(X_syn[:256], y_syn[:256]); p0 = c_stateless.predict_proba(X_q)
        c_reuse.fit(X_syn[:256], y_syn[:256]); p1 = c_reuse.predict_proba(X_q)
        c_reuse.fit(X_syn[:256], y_syn[:256]); p2 = c_reuse.predict_proba(X_q)
        torch.cuda.synchronize()
        max_dp = float(max(np.max(np.abs(p0 - p1)), np.max(np.abs(p0 - p2))))
        out["equivalence_max_abs_diff"] = max_dp
        print(f"  [WEIGHT-REUSE EQUIV] max|dp| = {max_dp:.2e}", flush=True)

        for W in [128, 1024, 8192]:
            st_fits, st_preds, wr_fits, wr_preds = [], [], [], []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_stateless.fit(X_syn[:W], y_syn[:W])
                torch.cuda.synchronize()
                st_fits.append((time.perf_counter() - t0) * 1000.0)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = c_stateless.predict_proba(X_q)
                torch.cuda.synchronize()
                st_preds.append((time.perf_counter() - t0) * 1000.0)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_reuse.fit(X_syn[:W], y_syn[:W])
                torch.cuda.synchronize()
                wr_fits.append((time.perf_counter() - t0) * 1000.0)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = c_reuse.predict_proba(X_q)
                torch.cuda.synchronize()
                wr_preds.append((time.perf_counter() - t0) * 1000.0)
            row = {
                "W": W,
                "stateless_fit_ms": float(np.mean(st_fits)),
                "stateless_predict_ms": float(np.mean(st_preds)),
                "weight_reuse_fit_ms": float(np.mean(wr_fits)),
                "weight_reuse_predict_ms": float(np.mean(wr_preds)),
                "fit_speedup": float(np.mean(st_fits) / np.mean(wr_fits)),
                "predict_ms": float(np.mean(wr_preds)),
                "stateless_total_ms": float(np.mean(st_fits) + np.mean(st_preds)),
                "weight_reuse_total_ms": float(np.mean(wr_fits) + np.mean(wr_preds)),
            }
            out["micro"].append(row)
            print(
                f"  [MICRO W={W:4d}] fit: {row['stateless_fit_ms']:5.1f} -> {row['weight_reuse_fit_ms']:5.1f}ms ({row['fit_speedup']:.2f}x) | "
                f"pred={row['predict_ms']:5.1f}ms | total: {row['stateless_total_ms']:5.1f} -> {row['weight_reuse_total_ms']:5.1f}ms",
                flush=True,
            )
        del c_stateless, c_reuse
        gc.collect()
        torch.cuda.empty_cache()
        _atomic_save(out_path, out)

    # 3B: 4-way End-to-End Matrix on Rialto, EEG_Eye_State, Insects_gradual
    st_map = {s["name"]: s for s in _load_suite_with_retry(max_n=7000, warmup=1000, subset=["Rialto", "EEG_Eye_State", "Insects_gradual"])}
    mh6_wins: List[Optional[int]] = [128, 256, 512, 1024, 2048, None]

    for nm in ["Rialto", "EEG_Eye_State", "Insects_gradual"]:
        if nm in out["streams"] and len(out["streams"][nm]) == 4:
            continue
        st = st_map[nm]
        X, y, C = st["X"], st["y"], st["n_classes"]
        res = out["streams"].get(nm, {})
        cfgs = [
            ("stateless_eager", 10**9, 1, False),
            ("weight_reuse_eager", 10**9, 1, True),
            ("weight_reuse_unif_R4", 0, 4, True),
            ("weight_reuse_diffkv_1024_R4", 1024, 4, True),
        ]
        for cname, wc, R, wr in cfgs:
            if cname in res:
                continue
            r = _run_mh_kv(X, y, C, mh6_wins, w_cut=wc, R=R, weight_reuse=wr, n_steps=24)
            res[cname] = r
            print(
                f"  [WR-4WAY] {nm:16s} {cname:27s} | Acc={r['metrics']['acc']:.4f} NLL={r['metrics']['nll']:.4f} | "
                f"thr={r['latency']['throughput_rows_per_s']:6.1f} r/s p95={r['latency']['p95_ms']:6.0f}ms VRAM={r['latency']['peak_vram_mb']/1024:.2f}G",
                flush=True,
            )
            out["streams"][nm] = res
            _atomic_save(out_path, out)

    print("=== EXP J PART 3 COMPLETE ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "cure_orig", "diffkv_heldout", "weight_reuse"], default="all")
    args = ap.parse_args()
    if args.part in ("all", "cure_orig"):
        run_cure_orig()
    if args.part in ("all", "diffkv_heldout"):
        run_diffkv_heldout()
    if args.part in ("all", "weight_reuse"):
        run_weight_reuse()


if __name__ == "__main__":
    main()
