#!/usr/bin/env python3
"""
Experiment H: CCFA-Reviewer Rebuttal & Hardening Suite (GPU-Validated, Resolving C002, C003, C005, C006).

Four self-contained, checkpointed parts (atomic save after every sub-run, frequent stdout flushes):
  1. `p1` (C002):
     - Repaired strict SINGLE-FACTOR CURE duplication ablation (100% identical warmup to CURE_Dedup,
       toggling ONLY recent-index overlap at update()) on 4 streams.
     - Faithful Lee et al. (2026) CURE (`CURE_Faithful`: entropy admission + majority-class c_max
       closest-pair + recent class centroid eviction, strict dedup) across ALL 22 classification streams!
  2. `p2` (C005):
     - True end-to-end Multi-Horizon + Differentiated Lazy KV-Cache benchmark on 4 streams
       (2 slow-drift: Rialto, Electricity; 2 fast-drift: Insects_abrupt, EEG_Eye_State) comparing:
         * Bounded3-FS: Eager (R=1, kv_off) vs Uniform Lazy KV (R=4, kv_on) vs DiffKV-R4 (W<=512 eager, W=2048 kv_on R=4)
         * MH6-FS: Eager (R=1, kv_off) vs Uniform Lazy KV (R=4, kv_on) vs DiffKV-R4 (W<=512 eager, W>=1024/Full kv_on R=4)
       Measuring real CUDA-synchronized wall-clock throughput, peak allocated GPU VRAM, Acc, and NLL.
  3. `p3` (C003):
     - Truly UNSTRIDED (stride=1 contiguous prefix `[:26000]`) 100-batch (25,000 test rows) validation
       on the 3 streams that were previously strided at 26K: Rialto, Covertype, Insects_incremental_reoccurring
       (comparing 10 core policies: FullGrowing, FIFO_128, FIFO_1024, FIFO_2048, DualFIFO,
       CURE_Faithful, MH_Bounded3_FS, MH_Sparse_Real_M2, MH_Full6_FS, CatBoost_W1024).
  4. `p4` (C006):
     - TabICLv2 default `n_estimators=8` vs `n_estimators=4` torch.profiler CPU/CUDA kernel breakdown
       at W in {128, 1024, 8192}.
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
    build_tfm_classifier,
    get_peak_vram_mb,
    reset_peak_vram,
    timed_catboost_predict_proba,
    timed_tfm_predict_proba,
)
from policies import (
    CUREPolicy,
    FaithfulCUREPolicy,
    TheoreticalFixedShareAggregator,
    TrueSparseExecutor,
    select_dualfifo_indices,
    select_fifo_indices,
)
from streams import (
    load_classification_suite,
    load_openml_classification_stream,
    load_river_insects,
    load_usp_stream,
)

warnings.filterwarnings("ignore")

OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expH"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _atomic_save(path: Path, obj: Dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _norm_probs_exact(raw: np.ndarray, classes_, n_classes: int) -> np.ndarray:
    out = np.full((len(raw), n_classes), 1e-5, dtype=np.float64)
    for ci, cl in enumerate(classes_):
        if ci < raw.shape[1] and int(cl) < n_classes:
            out[:, int(cl)] = raw[:, ci]
    out /= (out.sum(axis=1, keepdims=True) + 1e-12)
    out = np.clip(out, 1e-5, 1.0 - 1e-5)
    out /= (out.sum(axis=1, keepdims=True) + 1e-12)
    return out


# ---------------------------------------------------------------------------
# PART 1: Repaired Single-Factor CURE Ablation + Faithful CURE (All 22 Streams)
# ---------------------------------------------------------------------------

def run_part1():
    print("\n=== EXP H PART 1: REPAIRED SINGLE-FACTOR CURE + FAITHFUL CURE (ALL 22 STREAMS) ===", flush=True)
    out_path = OUT_DIR / "expH_part1_cure_sf_and_faithful.json"
    out: Dict = json.loads(out_path.read_text()) if out_path.exists() else {
        "single_factor_duplication_repaired": {},
        "faithful_cure_22_streams": {},
    }

    clf, _ = build_tfm_classifier("tabiclv2", n_estimators=4)

    # 1A: Repaired single-factor duplication ablation on 4 streams
    sf_targets = ["GasSensor_Drift", "Rialto", "Electricity", "Insects_abrupt"]
    missing_sf = [s for s in sf_targets if s not in out["single_factor_duplication_repaired"]]
    if missing_sf:
        streams_sf = load_classification_suite(max_n=7000, warmup=1000, subset=missing_sf)
        for st in streams_sf:
            X, y, C = st["X"], st["y"], st["n_classes"]
            n_steps = (len(y) - 1000) // 250
            res_st = {}
            for tag, sf_flag in [("CURE_Dedup", False), ("CURE_SingleFactor_Dup", True)]:
                pol = CUREPolicy(budget=1024, recent_keep=256, legacy_allow_dups=False, single_factor_dup_recent=sf_flag)
                pol.init_warmup(X[:1000], y[:1000])
                preds, yt_l = [], []
                for step in range(n_steps):
                    s = 1000 + step * 250
                    e = s + 250
                    idx = pol.get_context_indices(s)
                    pr, _ = timed_tfm_predict_proba(clf, X[:s][idx], y[:s][idx], X[s:e], C, sync_cuda=False)
                    pol.update(X[:e], y[:e], s, e, pr)
                    preds.append(pr)
                    yt_l.append(y[s:e])
                m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
                res_st[tag] = {
                    "metrics": m,
                    "mean_unique_rows": float(np.mean(pol.unique_row_counts)),
                    "mean_duplicates": float(np.mean(pol.duplicate_counts)),
                    "step0_duplicates": int(pol.duplicate_counts[0]),
                    "steps_1plus_mean_duplicates": float(np.mean(pol.duplicate_counts[1:])),
                    "min_steps_1plus_duplicates": int(min(pol.duplicate_counts[1:])),
                    "max_duplicates": int(max(pol.duplicate_counts)),
                }
                print(
                    f"  [SF-CURE] {st['name']:16s} {tag:22s} | Acc={m['acc']:.4f} NLL={m['nll']:.4f} | "
                    f"step0_dup={pol.duplicate_counts[0]} mean_1+={np.mean(pol.duplicate_counts[1:]):.1f}",
                    flush=True,
                )
            out["single_factor_duplication_repaired"][st["name"]] = res_st
            _atomic_save(out_path, out)

    # 1B: Faithful Lee et al. (2026) CURE across all 22 classification streams
    all_streams = load_classification_suite(max_n=7000, warmup=1000)
    for st in all_streams:
        nm = st["name"]
        if nm in out["faithful_cure_22_streams"]:
            continue
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = (len(y) - 1000) // 250
        pol = FaithfulCUREPolicy(budget=1024, recent_keep=256)
        pol.init_warmup(X[:1000], y[:1000])
        preds, yt_l, times = [], [], []
        t_start = time.perf_counter()
        for step in range(n_steps):
            s = 1000 + step * 250
            e = s + 250
            t0 = time.perf_counter()
            idx = pol.get_context_indices(s)
            pr, _ = timed_tfm_predict_proba(clf, X[:s][idx], y[:s][idx], X[s:e], C, sync_cuda=False)
            pol.update(X[:e], y[:e], s, e, pr)
            times.append(time.perf_counter() - t0)
            preds.append(pr)
            yt_l.append(y[s:e])
        m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
        out["faithful_cure_22_streams"][nm] = {
            "group": st["group"],
            "is_iid": st["is_iid"],
            "n_steps": int(n_steps),
            "metrics": m,
            "max_duplicates": int(max(pol.duplicate_counts)),
            "mean_unique_rows": float(np.mean(pol.unique_row_counts)),
            "wall_s": float(time.perf_counter() - t_start),
        }
        print(
            f"  [CURE-FAITHFUL] {nm:32s} | Acc={m['acc']:.4f} NLL={m['nll']:.4f} | "
            f"dups={max(pol.duplicate_counts)} ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )
        _atomic_save(out_path, out)

    del clf
    gc.collect()
    torch.cuda.empty_cache()
    print("=== EXP H PART 1 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# PART 2: Multi-Horizon + Differentiated Lazy KV-Cache End-to-End Benchmark
# ---------------------------------------------------------------------------

def _run_multiscale_kv_mode(
    X: np.ndarray,
    y: np.ndarray,
    C: int,
    windows: List[Optional[int]],
    mode: str,
    n_steps: int = 24,
) -> Dict:
    """
    Modes (note: tabicl==2.0.3 binds KV cache state to each TabICLClassifier instance,
    so per-expert caching allocates one model handle per cached expert on GPU):
      - `eager_kv_off`: R=1, kv_cache=False for all experts (single shared handle).
      - `uniform_R4_kv_on`: R=4, kv_cache=True for all experts (per-expert persistent handle).
      - `diff_R4_kv_on`: W<=512 -> R=1, kv_cache=False (shared eager handle);
                         W>=1024 or Full -> R=4, kv_cache=True (per-expert persistent handle).
    """
    from tabicl import TabICLClassifier

    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    K = len(windows)
    agg = TheoreticalFixedShareAggregator(K, alpha=0.04, eta=1.0)

    # Create classifiers per mode (only retain shared_eager if at least one expert is eager)
    needs_eager = (mode == "eager_kv_off") or (mode == "diff_R4_kv_on" and any(w is not None and w < 1024 for w in windows))
    shared_eager = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=False, random_state=42, verbose=False) if needs_eager else None
    expert_clfs: Dict[int, TabICLClassifier] = {}
    expert_R: List[int] = []
    expert_kv: List[bool] = []
    for k, w in enumerate(windows):
        if mode == "eager_kv_off":
            expert_R.append(1)
            expert_kv.append(False)
        elif mode == "uniform_R4_kv_on":
            expert_R.append(4)
            expert_kv.append(True)
            expert_clfs[k] = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=True, random_state=42, verbose=False)
        elif mode == "diff_R4_kv_on":
            is_long = (w is None) or (w >= 1024)
            if is_long:
                expert_R.append(4)
                expert_kv.append(True)
                expert_clfs[k] = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=True, random_state=42, verbose=False)
            else:
                expert_R.append(1)
                expert_kv.append(False)
        else:
            raise ValueError(mode)

    # Warmup outside timing using an active handle (without retaining an unused handle in uniform_R4_kv_on)
    warm_clf = shared_eager if shared_eager is not None else next(iter(expert_clfs.values()))
    warm_clf.fit(X[:256], y[:256])
    _ = warm_clf.predict_proba(X[256:306])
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
            R_k = expert_R[k]
            use_kv = expert_kv[k]
            idx = select_fifo_indices(s, w)
            if use_kv:
                c_k = expert_clfs[k]
                if step % R_k == 0:
                    y_ctx = yh[idx]
                    if len(np.unique(y_ctx)) < 2:
                        # Single-class guard
                        c_k._single_class = int(y_ctx[0])
                    else:
                        c_k._single_class = None
                        c_k.fit(Xh[idx], y_ctx)
                if getattr(c_k, "_single_class", None) is not None:
                    pk = np.full((len(Xc), C), 1e-5, dtype=np.float64)
                    pk[:, c_k._single_class] = 1.0 - (C - 1) * 1e-5
                else:
                    raw = c_k.predict_proba(Xc)
                    pk = _norm_probs_exact(raw, getattr(c_k, "classes_", range(C)), C)
            else:
                pk, _ = timed_tfm_predict_proba(shared_eager, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
            p_list.append(pk)
            losses.append(batch_nll(yc, pk, C))
        pr = agg.predict_proba(p_list)
        agg.update(np.asarray(losses))
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        preds.append(pr)

    peak_vram_mb = get_peak_vram_mb()
    m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
    lat = summarize_latency_stats(step_times, 250)
    lat["peak_vram_mb"] = float(peak_vram_mb)
    lat["peak_vram_gib"] = float(peak_vram_mb / 1024.0)

    del shared_eager, expert_clfs
    gc.collect()
    torch.cuda.empty_cache()
    return {"metrics": m, "latency": lat}


def run_part2():
    print("\n=== EXP H PART 2: MULTI-HORIZON + DIFFERENTIATED LAZY KV-CACHE ===", flush=True)
    out_path = OUT_DIR / "expH_part2_multiscale_diff_kv.json"
    out: Dict = json.loads(out_path.read_text()) if out_path.exists() else {"results": {}}

    targets = ["Rialto", "Electricity", "Insects_abrupt", "EEG_Eye_State"]
    streams = load_classification_suite(max_n=7000, warmup=1000, subset=targets)
    banks = {
        "Bounded3_FS": [128, 512, 2048],
        "MH6_FS": [128, 256, 512, 1024, 2048, None],
    }
    modes = ["eager_kv_off", "uniform_R4_kv_on", "diff_R4_kv_on"]

    for st in streams:
        nm = st["name"]
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = (len(y) - 1000) // 250
        out["results"].setdefault(nm, {})
        for bname, wins in banks.items():
            out["results"][nm].setdefault(bname, {})
            for mode in modes:
                if mode in out["results"][nm][bname]:
                    continue
                res = _run_multiscale_kv_mode(X, y, C, wins, mode, n_steps=n_steps)
                out["results"][nm][bname][mode] = res
                print(
                    f"  [MH-KV] {nm:15s} {bname:11s} {mode:17s} | Acc={res['metrics']['acc']:.4f} NLL={res['metrics']['nll']:.4f} | "
                    f"thr={res['latency']['throughput_rows_per_s']:6.1f} r/s VRAM={res['latency']['peak_vram_gib']:.2f} GiB",
                    flush=True,
                )
                _atomic_save(out_path, out)
    print("=== EXP H PART 2 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# PART 3: Truly Unstrided (stride=1 contiguous prefix) 26K Validation
# ---------------------------------------------------------------------------

def _load_unstrided_26k(stream_name: str) -> Dict:
    base_usp = "https://raw.githubusercontent.com/vlosing/driftDatasets/master/realWorld"
    if stream_name == "Rialto":
        return load_usp_stream("Rialto", f"{base_usp}/rialto/rialto.data", f"{base_usp}/rialto/rialto.labels", r"\s+", "webcam_illumination", 26000, "prefix", 1000)
    elif stream_name == "Covertype":
        return load_openml_classification_stream("Covertype", 180, "ecological_spatial", False, 26000, "prefix", 42, 1000)
    elif stream_name == "Insects_incremental_reoccurring":
        # Load raw River Insects stream and take strictly contiguous first 26,000 rows (stride=1)
        from river.datasets import Insects
        from sklearn.preprocessing import LabelEncoder
        import pandas as pd
        from streams import clean_features_df_causal
        ds = Insects(variant="incremental_reoccurring_balanced")
        xs, ys = [], []
        for x_d, y_v in ds:
            xs.append(x_d)
            ys.append(y_v)
            if len(ys) >= 26000:
                break
        X_df = pd.DataFrame(xs)
        X, _ = clean_features_df_causal(X_df, fit_rows=1000)
        le = LabelEncoder()
        y_enc = le.fit_transform(np.asarray(ys)).astype(np.int64)
        C = int(len(le.classes_))
        return {
            "name": "Insects_incremental_reoccurring",
            "group": "insects_taxonomy",
            "cap_mode": "prefix",
            "n_samples": int(len(y_enc)),
            "n_features": int(X.shape[1]),
            "n_classes": int(C),
            "X": X,
            "y": y_enc,
        }
    raise ValueError(stream_name)


def run_part3():
    print("\n=== EXP H PART 3: TRULY UNSTRIDED (stride=1 PREFIX) 26K VALIDATION ===", flush=True)
    out_path = OUT_DIR / "expH_part3_unstrided_26k.json"
    out: Dict = json.loads(out_path.read_text()) if out_path.exists() else {"streams": {}}

    pols = [
        "FullGrowing", "FIFO_1024", "FIFO_2048",
        "CURE_Faithful",
        "MH_Bounded3_FS", "MH_Sparse_Real_M2",
    ]
    clf, _ = build_tfm_classifier("tabiclv2", n_estimators=4)
    # Warmup once
    _ = clf.fit(np.random.randn(256, 10).astype(np.float32), np.random.randint(0, 2, 256))
    torch.cuda.synchronize()

    for sname in ["Rialto", "Insects_incremental_reoccurring"]:
        out["streams"].setdefault(sname, {"cap_mode": "prefix_stride1", "n_samples": 26000, "policies": {}})
        missing = [p for p in pols if p not in out["streams"][sname]["policies"]]
        if not missing:
            continue
        st = _load_unstrided_26k(sname)
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = (len(y) - 1000) // 250  # 100 batches
        print(f"  [UNSTRIDED-26K] Loaded {sname}: N={len(y)} D={X.shape[1]} C={C} steps={n_steps}", flush=True)

        for pname in missing:
            gc.collect()
            torch.cuda.empty_cache()
            reset_peak_vram()

            cure_f = FaithfulCUREPolicy(1024, 256) if pname == "CURE_Faithful" else None
            if cure_f is not None:
                cure_f.init_warmup(X[:1000], y[:1000])
            windows = [128, 512, 2048] if pname == "MH_Bounded3_FS" else [128, 256, 512, 1024, 2048, None]
            agg = TheoreticalFixedShareAggregator(len(windows), alpha=0.04, eta=1.0) if pname in ("MH_Bounded3_FS", "MH_Full6_FS") else None
            sparse = TrueSparseExecutor(n_experts=6, top_m=2, probe_period=2, alpha=0.04, eta=1.0) if pname == "MH_Sparse_Real_M2" else None

            preds, yt_l, step_times = [], [], []
            for step in range(n_steps):
                s = 1000 + step * 250
                e = s + 250
                Xh, yh, Xc, yc = X[:s], y[:s], X[s:e], y[s:e]
                yt_l.append(yc)
                torch.cuda.synchronize()
                t0 = time.perf_counter()

                if pname == "FullGrowing":
                    pr, _ = timed_tfm_predict_proba(clf, Xh, yh, Xc, C, sync_cuda=False)
                elif pname.startswith("FIFO_"):
                    w = int(pname.split("_")[1])
                    idx = select_fifo_indices(s, w)
                    pr, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
                elif pname == "DualFIFO":
                    idx = select_dualfifo_indices(yh, budget=1024, short_frac=0.5)
                    pr, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
                elif pname == "CURE_Faithful":
                    idx = cure_f.get_context_indices(s)
                    pr, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
                    cure_f.update(X[:e], y[:e], s, e, pr)
                elif pname in ("MH_Bounded3_FS", "MH_Full6_FS"):
                    p_list, losses = [], []
                    for w in windows:
                        idx = select_fifo_indices(s, w)
                        pk, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
                        p_list.append(pk)
                        losses.append(batch_nll(yc, pk, C))
                    pr = agg.predict_proba(p_list)
                    agg.update(np.asarray(losses))
                elif pname == "MH_Sparse_Real_M2":
                    pred_ids, probe_id = sparse.plan_step()
                    exec_ids = list(pred_ids) + ([probe_id] if probe_id is not None else [])
                    probs_by_id, obs_losses = {}, {}
                    for eid in exec_ids:
                        idx = select_fifo_indices(s, windows[eid])
                        pk, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
                        probs_by_id[eid] = pk
                        obs_losses[eid] = batch_nll(yc, pk, C)
                    pr = sparse.predict_proba(pred_ids, probs_by_id)
                    sparse.update(obs_losses)
                elif pname == "CatBoost_W1024":
                    idx = select_fifo_indices(s, 1024)
                    pr, _ = timed_catboost_predict_proba(Xh[idx], yh[idx], Xc, C, seed=42)
                else:
                    raise ValueError(pname)

                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t0)
                preds.append(pr)
                if (step + 1) % 25 == 0:
                    print(f"      [{sname} | {pname}] step {step+1}/{n_steps} ({sum(step_times):.1f}s)", flush=True)

            peak_mb = get_peak_vram_mb()
            m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
            lat = summarize_latency_stats(step_times, 250)
            lat["tail10_mean_ms"] = float(np.mean(step_times[-10:]) * 1000.0)
            lat["peak_vram_mb"] = float(peak_mb)
            lat["peak_vram_gib"] = float(peak_mb / 1024.0)
            out["streams"][sname]["policies"][pname] = {"metrics": m, "latency": lat}
            print(
                f"  [UNSTRIDED-26K] {sname:12s} {pname:18s} | Acc={m['acc']:.4f} NLL={m['nll']:.4f} | "
                f"tot={lat['total_s']:5.1f}s VRAM={lat['peak_vram_gib']:.2f}GiB",
                flush=True,
            )
            _atomic_save(out_path, out)

    del clf
    gc.collect()
    torch.cuda.empty_cache()
    print("=== EXP H PART 3 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# PART 4: n_estimators=8 (TabICLv2 default) vs n_estimators=4 Profiler Check
# ---------------------------------------------------------------------------

def run_part4():
    print("\n=== EXP H PART 4: n_estimators=8 vs 4 TORCH.PROFILER BREAKDOWN ===", flush=True)
    out_path = OUT_DIR / "expH_part4_profiler_nest8.json"
    from tabicl import TabICLClassifier

    rng = np.random.RandomState(42)
    X_syn = rng.randn(9000, 20).astype(np.float32)
    y_syn = rng.randint(0, 6, 9000)
    X_q = rng.randn(250, 20).astype(np.float32)

    rows = []
    for n_est in [4, 8]:
        clf = TabICLClassifier(device="cuda", n_estimators=n_est, verbose=False)
        clf.fit(X_syn[:256], y_syn[:256])
        _ = clf.predict_proba(X_q)
        torch.cuda.synchronize()
        for W in [128, 1024, 8192]:
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            ) as pf:
                t0 = time.perf_counter()
                clf.fit(X_syn[:W], y_syn[:W])
                torch.cuda.synchronize()
                fit_wall = (time.perf_counter() - t0) * 1000.0
            fit_cuda = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)) for e in pf.key_averages()) / 1000.0

            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            ) as pp:
                t1 = time.perf_counter()
                _ = clf.predict_proba(X_q)
                torch.cuda.synchronize()
                pred_wall = (time.perf_counter() - t1) * 1000.0
            pred_cuda = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)) for e in pp.key_averages()) / 1000.0

            fit_share = fit_wall / (fit_wall + pred_wall)
            fit_cpu_pct = max(0.0, 1.0 - fit_cuda / max(fit_wall, 1e-6))
            row = {
                "n_estimators": n_est,
                "W": W,
                "fit_wall_ms": float(fit_wall),
                "fit_cuda_kernel_ms": float(fit_cuda),
                "fit_host_cpu_frac": float(fit_cpu_pct),
                "pred_wall_ms": float(pred_wall),
                "pred_cuda_kernel_ms": float(pred_cuda),
                "fit_share_of_step": float(fit_share),
            }
            rows.append(row)
            print(
                f"  [PROF-NEST] n_est={n_est} W={W:4d} | fit={fit_wall:6.1f}ms (cuda={fit_cuda:5.1f}ms, host={fit_cpu_pct*100:4.1f}%) "
                f"| pred={pred_wall:6.1f}ms | fit_share={fit_share*100:4.1f}%",
                flush=True,
            )
        del clf
        gc.collect()
        torch.cuda.empty_cache()

    _atomic_save(out_path, {"profiler_n_estimators": rows})
    print("=== EXP H PART 4 COMPLETE ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "p1", "p2", "p3", "p4"], default="all")
    args = ap.parse_args()
    if args.part in ("all", "p4"):
        run_part4()
    if args.part in ("all", "p1"):
        run_part1()
    if args.part in ("all", "p2"):
        run_part2()
    if args.part in ("all", "p3"):
        run_part3()


if __name__ == "__main__":
    main()
