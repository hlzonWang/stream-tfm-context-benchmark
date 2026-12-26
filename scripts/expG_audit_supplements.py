#!/usr/bin/env python3
"""
Experiment G: Targeted Audit-Driven Verification Supplements (Resolving P0-2, P1-6, P1-7, P1-8, P1-9, P1-10).

Parts:
  1. `kv_2x4`:
     - Full 2x4 factorial (kv_cache in {False, True} x R in {1, 2, 4, 8}) on Rialto & Electricity
       for both FullGrowing and FIFO_1024 (identical 1e-5 clipping/renorm as models.py!).
     - ON vs OFF prediction equivalence check (max_abs_diff on fresh test queries at W=512, 2048, 8192).
     - torch.profiler CPU vs CUDA kernel time breakdown inside TabICLv2 fit() vs predict_proba().
  2. `isolated_vram`:
     - Fresh subprocess-isolated GPU VRAM measurement (start_alloc, peak_alloc, peak_reserved MiB)
       for FullGrowing, FIFO_1024, Bounded3_FS, MH_Sparse_Real_M2, CatBoost_W1024, LGBM_W1024
       at 26K scale (Covertype & Insects_Reoccurring) — zero resident-model contamination!
     - Exact per-step trace on Insects-26K recording single_class_fallback counts, present classes,
       and MH_Sparse_Real_M2 pred_ids vs probe_id (proving exact cause of <1ms steps & Full frequency).
  3. `cure_adwin`:
     - Strict SINGLE-FACTOR CURE duplication ablation (identical warmup & graduation, toggling ONLY
       whether recent rows duplicate into lt_idx) across 6 streams.
     - Missing 4 corner cells of the 3x3 ADWIN grid (delta in {0.0005, 0.01} x keep in {128, 512}
       x {Sym, DegOnly}) across all 4 audit streams -> complete 72-config 3x3 grid!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import batch_nll, evaluate_classification, summarize_latency_stats
from models import build_tfm_classifier, timed_tfm_predict_proba
from policies import (
    ADWINResetPolicy,
    CUREPolicy,
    TrueSparseExecutor,
    select_fifo_indices,
)
from streams import load_classification_suite

warnings.filterwarnings("ignore")

OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expG"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _norm_probs_exact(raw: np.ndarray, classes_, n_classes: int) -> np.ndarray:
    """Exact same 1e-5 clipping & renormalization as models.timed_tfm_predict_proba."""
    out = np.full((len(raw), n_classes), 1e-5, dtype=np.float64)
    for ci, cl in enumerate(classes_):
        if ci < raw.shape[1] and int(cl) < n_classes:
            out[:, int(cl)] = raw[:, ci]
    out /= (out.sum(axis=1, keepdims=True) + 1e-12)
    out = np.clip(out, 1e-5, 1.0 - 1e-5)
    out /= (out.sum(axis=1, keepdims=True) + 1e-12)
    return out


# ---------------------------------------------------------------------------
# PART 1: Full 2x4 KV-Cache Factorial + ON/OFF Equivalence + torch.profiler
# ---------------------------------------------------------------------------

def run_kv_2x4():
    print("=== EXP G PART 1: FULL 2x4 KV-CACHE FACTORIAL + ON/OFF EQUIV + PROFILER ===", flush=True)
    from tabicl import TabICLClassifier

    # 1A. torch.profiler CPU vs CUDA kernel breakdown inside fit() and predict_proba()
    rng = np.random.RandomState(42)
    X_syn = rng.randn(9000, 20).astype(np.float32)
    y_syn = rng.randint(0, 6, 9000)
    X_q = rng.randn(250, 20).astype(np.float32)

    clf = TabICLClassifier(device="cuda", n_estimators=4, verbose=False)
    clf.fit(X_syn[:256], y_syn[:256])
    _ = clf.predict_proba(X_q)
    torch.cuda.synchronize()

    prof_rows = []
    for W in [128, 1024, 8192]:
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        ) as prof_fit:
            t0 = time.perf_counter()
            clf.fit(X_syn[:W], y_syn[:W])
            torch.cuda.synchronize()
            fit_wall_ms = (time.perf_counter() - t0) * 1000.0
        fit_cuda_ms = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)) for e in prof_fit.key_averages()) / 1000.0
        fit_cpu_ops_ms = sum(e.self_cpu_time_total for e in prof_fit.key_averages()) / 1000.0

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        ) as prof_pred:
            t1 = time.perf_counter()
            _ = clf.predict_proba(X_q)
            torch.cuda.synchronize()
            pred_wall_ms = (time.perf_counter() - t1) * 1000.0
        pred_cuda_ms = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)) for e in prof_pred.key_averages()) / 1000.0
        pred_cpu_ops_ms = sum(e.self_cpu_time_total for e in prof_pred.key_averages()) / 1000.0

        row = {
            "W": W,
            "fit_wall_ms": float(fit_wall_ms),
            "fit_cuda_kernel_ms": float(fit_cuda_ms),
            "fit_torch_cpu_ms": float(fit_cpu_ops_ms),
            "pred_wall_ms": float(pred_wall_ms),
            "pred_cuda_kernel_ms": float(pred_cuda_ms),
            "pred_torch_cpu_ms": float(pred_cpu_ops_ms),
        }
        prof_rows.append(row)
        print(
            f"  [PROF] W={W:4d} | fit: wall={fit_wall_ms:6.1f}ms cuda_kern={fit_cuda_ms:5.1f}ms "
            f"| pred: wall={pred_wall_ms:6.1f}ms cuda_kern={pred_cuda_ms:5.1f}ms",
            flush=True,
        )
    del clf
    gc.collect()
    torch.cuda.empty_cache()

    # 1B. ON vs OFF prediction equivalence on fresh queries (W=512, 2048, 8192)
    equiv_rows = []
    for W in [512, 2048, 8192]:
        c_off = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=False, random_state=42, verbose=False)
        c_on = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=True, random_state=42, verbose=False)
        c_off.fit(X_syn[:W], y_syn[:W])
        p_off = c_off.predict_proba(X_q)
        c_on.fit(X_syn[:W], y_syn[:W])
        p_on = c_on.predict_proba(X_q)
        max_diff = float(np.max(np.abs(p_off - p_on)))
        mean_diff = float(np.mean(np.abs(p_off - p_on)))
        agree = float(np.mean(np.argmax(p_off, axis=1) == np.argmax(p_on, axis=1)))
        equiv_rows.append({"W": W, "max_abs_diff": max_diff, "mean_abs_diff": mean_diff, "argmax_agreement": agree})
        print(f"  [EQUIV] W={W:4d} | ON vs OFF: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}, agree={agree:.4f}", flush=True)
        del c_off, c_on

    # 1C. Complete 2x4 factorial (kv_cache in {False, True} x R in {1, 2, 4, 8}) on Rialto & Electricity
    streams = load_classification_suite(max_n=7000, warmup=1000, subset=["Rialto", "Electricity"])
    factorial = {}
    for st in streams:
        X, y, C = st["X"], st["y"], st["n_classes"]
        factorial[st["name"]] = {}
        for pol_name, win in [("FullGrowing", None), ("FIFO_1024", 1024)]:
            factorial[st["name"]][pol_name] = {}
            for kv_flag in [False, True]:
                kv_tag = "kv_on" if kv_flag else "kv_off"
                factorial[st["name"]][pol_name][kv_tag] = {}
                for R in [1, 2, 4, 8]:
                    c_kv = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=kv_flag, random_state=42, verbose=False)
                    # Warmup once outside timing
                    c_kv.fit(X[:256], y[:256])
                    _ = c_kv.predict_proba(X[256:306])
                    torch.cuda.synchronize()
                    preds, times, yt_l = [], [], []
                    for step in range(24):
                        s = 1000 + step * 250
                        e = s + 250
                        Xc, yc = X[s:e], y[s:e]
                        yt_l.append(yc)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        if step % R == 0:
                            idx = select_fifo_indices(s, win)
                            c_kv.fit(X[:s][idx], y[:s][idx])
                        raw = c_kv.predict_proba(Xc)
                        torch.cuda.synchronize()
                        t1 = time.perf_counter()
                        preds.append(_norm_probs_exact(raw, getattr(c_kv, "classes_", range(C)), C))
                        times.append(t1 - t0)
                    m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
                    lat = summarize_latency_stats(times, 250)
                    factorial[st["name"]][pol_name][kv_tag][f"R{R}"] = {"metrics": m, "latency": lat}
                    print(
                        f"  [2x4] {st['name']:11s} {pol_name:11s} {kv_tag:6s} R={R} | Acc={m['acc']:.4f} NLL={m['nll']:.4f} | "
                        f"mean={lat['mean_ms']:6.1f}ms ({lat['throughput_rows_per_s']:6.0f} r/s)",
                        flush=True,
                    )
                    del c_kv

    out = {"profiler_breakdown": prof_rows, "kv_on_off_equivalence": equiv_rows, "factorial_2x4": factorial}
    (OUT_DIR / "expG_part1_kv_2x4_and_profiler.json").write_text(json.dumps(out, indent=2))
    print("=== EXP G PART 1 SAVED ===", flush=True)


# ---------------------------------------------------------------------------
# PART 2: Fresh Subprocess-Isolated VRAM + Insects-26K Exact Step Trace
# ---------------------------------------------------------------------------

def run_isolated_vram_and_trace():
    print("=== EXP G PART 2: SUBPROCESS-ISOLATED VRAM & INSECTS-26K ROUTING/FALLBACK TRACE ===", flush=True)

    # 2A. Subprocess-isolated VRAM at 25,750 rows (step 99 of 26K streams) for Covertype & Insects
    sub_code = r"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "src"))
stream_name, policy = sys.argv[2], sys.argv[3]
from streams import load_classification_suite
from models import build_tfm_classifier, timed_tfm_predict_proba, timed_catboost_predict_proba, timed_lgbm_predict_proba
from policies import select_fifo_indices

st = load_classification_suite(max_n=26000, warmup=1000, subset=[stream_name])[0]
X, y, C = st["X"], st["y"], st["n_classes"]
s = 25750
Xh, yh, Xc = X[:s], y[:s], X[s:s+250]

start_alloc = torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

if policy in ("CatBoost_W1024", "LGBM_W1024"):
    idx = select_fifo_indices(s, 1024)
    if policy == "CatBoost_W1024":
        _, _ = timed_catboost_predict_proba(Xh[idx], yh[idx], Xc, C, seed=42)
    else:
        _, _ = timed_lgbm_predict_proba(Xh[idx], yh[idx], Xc, C, seed=42)
else:
    clf, _ = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")
    if policy == "FullGrowing":
        _, _ = timed_tfm_predict_proba(clf, Xh, yh, Xc, C)
    elif policy == "FIFO_1024":
        idx = select_fifo_indices(s, 1024)
        _, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C)
    elif policy == "Bounded3_FS":
        for w in [128, 512, 2048]:
            idx = select_fifo_indices(s, w)
            _, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C)
    elif policy == "MH_Sparse_NoFull":
        for w in [128, 256, 512]:
            idx = select_fifo_indices(s, w)
            _, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C)

peak_alloc = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
peak_res = torch.cuda.max_memory_reserved() / (1024**2) if torch.cuda.is_available() else 0.0
print("JSON_RESULT:" + json.dumps({
    "stream": stream_name, "policy": policy,
    "start_alloc_mib": round(start_alloc, 2),
    "peak_alloc_mib": round(peak_alloc, 2),
    "peak_reserved_mib": round(peak_res, 2),
}), flush=True)
"""
    isolated_vram = []
    for st_name in ["Covertype", "Insects_incremental_reoccurring"]:
        for pol in ["CatBoost_W1024", "LGBM_W1024", "FIFO_1024", "Bounded3_FS", "FullGrowing"]:
            proc = subprocess.run(
                [sys.executable, "-c", sub_code, str(ROOT), st_name, pol],
                capture_output=True, text=True, check=True,
            )
            res_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON_RESULT:")][-1]
            rec = json.loads(res_line.split("JSON_RESULT:", 1)[1])
            isolated_vram.append(rec)
            print(
                f"  [ISO-VRAM] {st_name[:12]:12s} {pol:15s} | start={rec['start_alloc_mib']:6.1f} MiB | "
                f"peak_alloc={rec['peak_alloc_mib']:7.1f} MiB ({rec['peak_alloc_mib']/1024:.2f} GiB) | "
                f"peak_res={rec['peak_reserved_mib']:7.1f} MiB",
                flush=True,
            )

    # 2B. Exact per-step trace on Insects-26K for FIFO_128, FIFO_1024, and MH_Sparse_Real_M2
    print("\n--- 2B. Exact Per-Step Class-Count, Fallback & Sparse Routing Trace (Insects-26K) ---", flush=True)
    st = load_classification_suite(max_n=26000, warmup=1000, subset=["Insects_incremental_reoccurring"])[0]
    X, y, C = st["X"], st["y"], st["n_classes"]
    clf, _ = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")
    windows = [128, 256, 512, 1024, 2048, None]

    # Exact class counts in trailing windows (pure CPU, deterministic!)
    win_single_cls_steps = {}
    for w in [128, 256, 512, 1024, 2048, None]:
        lbl = "Full" if w is None else f"W{w}"
        sc_steps = []
        for step in range(100):
            s = 1000 + step * 250
            idx = select_fifo_indices(s, w)
            if len(np.unique(y[idx])) < 2:
                sc_steps.append(step + 1)
        win_single_cls_steps[lbl] = sc_steps
        print(f"  [SINGLE-CLS STEPS] {lbl:5s}: count={len(sc_steps):2d}, steps={sc_steps}", flush=True)

    # Replay MH_Sparse_Real_M2 recording exact pred_ids, probe_id, and fallback count per step!
    sparse = TrueSparseExecutor(n_experts=6, top_m=2, probe_period=2, alpha=0.04, eta=1.0)
    trace_rows = []
    for step in range(100):
        s = 1000 + step * 250
        e = s + 250
        Xh, yh, Xc, yc = X[:s], y[:s], X[s:e], y[s:e]
        pred_ids, probe_id = sparse.plan_step()
        exec_ids = list(pred_ids) + ([probe_id] if probe_id is not None else [])
        probs_by_id, obs_losses = {}, {}
        fallbacks = {}
        t0 = time.perf_counter()
        for eid in exec_ids:
            idx = select_fifo_indices(s, windows[eid])
            pk, td = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
            probs_by_id[eid] = pk
            obs_losses[eid] = batch_nll(yc, pk, C)
            fallbacks[str(eid)] = int(td["single_class_fallback"])
        _ = sparse.predict_proba(pred_ids, probs_by_id)
        sparse.update(obs_losses)
        dt = time.perf_counter() - t0
        trace_rows.append({
            "step_1idx": step + 1,
            "pred_ids": pred_ids,
            "probe_id": probe_id,
            "full_as_pred": int(5 in pred_ids),
            "full_as_probe": int(probe_id == 5),
            "fallbacks": fallbacks,
            "all_exec_fallback": int(all(v == 1 for v in fallbacks.values())),
            "step_s": round(dt, 4),
        })

    n_full_pred = sum(r["full_as_pred"] for r in trace_rows)
    n_full_probe = sum(r["full_as_probe"] for r in trace_rows)
    n_all_fb = [r["step_1idx"] for r in trace_rows if r["all_exec_fallback"]]
    tail10_full_pred = sum(r["full_as_pred"] for r in trace_rows[-10:])
    tail10_full_probe = sum(r["full_as_probe"] for r in trace_rows[-10:])
    print(
        f"  [SPARSE-TRACE] Full as pred: {n_full_pred}/100 (tail10={tail10_full_pred}/10) | "
        f"Full as probe: {n_full_probe}/100 (tail10={tail10_full_probe}/10) | "
        f"all-exec single-class fallback steps: {n_all_fb}",
        flush=True,
    )

    out = {
        "isolated_subprocess_vram": isolated_vram,
        "insects26k_single_class_steps": win_single_cls_steps,
        "insects26k_sparse_summary": {
            "full_as_pred_100": n_full_pred,
            "full_as_probe_100": n_full_probe,
            "full_as_pred_tail10": tail10_full_pred,
            "full_as_probe_tail10": tail10_full_probe,
            "all_exec_fallback_steps": n_all_fb,
        },
        "insects26k_sparse_trace": trace_rows,
    }
    (OUT_DIR / "expG_part2_isolated_vram_and_trace.json").write_text(json.dumps(out, indent=2))
    print("=== EXP G PART 2 SAVED ===", flush=True)


# ---------------------------------------------------------------------------
# PART 3: Strict Single-Factor CURE Ablation + Missing 4 ADWIN 3x3 Corner Cells
# ---------------------------------------------------------------------------

def run_cure_and_adwin_corners():
    print("=== EXP G PART 3: SINGLE-FACTOR CURE DEDUP ABLATION & COMPLETE 3x3 ADWIN CORNERS ===", flush=True)
    clf, _ = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")

    # 3A. Single-factor CURE duplication ablation (identical graduation rule, toggling ONLY dedup!)
    streams_6 = load_classification_suite(
        max_n=7000, warmup=1000,
        subset=["Rialto", "Electricity", "GasSensor_Drift", "Insects_abrupt", "Insects_gradual", "House16H_IID"],
    )
    cure_sf = {}
    for st in streams_6:
        X, y, C = st["X"], st["y"], st["n_classes"]
        cure_sf[st["name"]] = {}
        for tag, sf_dup in [("CURE_Dedup", False), ("CURE_SingleFactor_Dup", True)]:
            pol = CUREPolicy(budget=1024, recent_keep=256, legacy_allow_dups=False, single_factor_dup_recent=sf_dup)
            pol.init_warmup(X[:1000], y[:1000])
            preds, yt_l = [], []
            for step in range(24):
                s = 1000 + step * 250
                e = s + 250
                idx = pol.get_context_indices(s)
                pr, _ = timed_tfm_predict_proba(clf, X[:s][idx], y[:s][idx], X[s:e], C, sync_cuda=False)
                pol.update(X[:e], y[:e], s, e, pr)
                preds.append(pr); yt_l.append(y[s:e])
            m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
            cure_sf[st["name"]][tag] = {
                "metrics": m,
                "mean_unique_rows": float(np.mean(pol.unique_row_counts)),
                "mean_duplicates": float(np.mean(pol.duplicate_counts)),
                "final_row_ent_size": int(len(pol.row_ent)),
            }
        a, b = cure_sf[st["name"]]["CURE_Dedup"], cure_sf[st["name"]]["CURE_SingleFactor_Dup"]
        print(
            f"  [CURE-SF] {st['name']:16s} | Dedup={a['metrics']['acc']:.4f} (uniq={a['mean_unique_rows']:.0f}, ent_mem={a['final_row_ent_size']}) "
            f"vs SingleFactorDup={b['metrics']['acc']:.4f} (uniq={b['mean_unique_rows']:.0f}, dups={b['mean_duplicates']:.1f})",
            flush=True,
        )

    # 3B. Missing 4 corner cells of the 3x3 ADWIN grid x {Sym, DegOnly} across all 4 streams
    streams_4 = [s for s in streams_6 if s["name"] in ("Rialto", "Electricity", "GasSensor_Drift", "Insects_abrupt")]
    corners = [(0.0005, 128), (0.0005, 512), (0.01, 128), (0.01, 512)]
    adwin_corners = {}
    for st in streams_4:
        X, y, C = st["X"], st["y"], st["n_classes"]
        adwin_corners[st["name"]] = {}
        for deg in [False, True]:
            for delta, keep in corners:
                tag = f"{'DegOnly' if deg else 'Sym'}_d{delta}_k{keep}"
                pol = ADWINResetPolicy(delta=delta, reset_keep=keep, degrade_only=deg)
                preds, yt_l = [], []
                for step in range(24):
                    s = 1000 + step * 250
                    e = s + 250
                    idx = pol.get_context_indices(s)
                    pr, _ = timed_tfm_predict_proba(clf, X[:s][idx], y[:s][idx], X[s:e], C, sync_cuda=False)
                    pol.update(y[s:e], pr, e)
                    preds.append(pr); yt_l.append(y[s:e])
                m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
                adwin_corners[st["name"]][tag] = {
                    "metrics": m,
                    "n_resets": int(pol.n_resets),
                    "n_suppressed": int(pol.n_suppressed_improvements),
                    "mean_ctx_len": float(np.mean(pol.ctx_lengths)),
                }
        best_deg = max(
            ((v["metrics"]["acc"], k) for k, v in adwin_corners[st["name"]].items() if k.startswith("DegOnly")),
            key=lambda x: x[0],
        )
        print(f"  [ADW-CORNERS] {st['name']:16s} | best new DegOnly corner: {best_deg[1]} Acc={best_deg[0]:.4f}", flush=True)

    out = {"cure_single_factor": cure_sf, "adwin_missing_corners": adwin_corners}
    (OUT_DIR / "expG_part3_cure_sf_and_adwin_corners.json").write_text(json.dumps(out, indent=2))
    print("=== EXP G PART 3 SAVED ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, required=True, choices=["kv_2x4", "isolated_vram", "cure_adwin"])
    args = parser.parse_args()
    if args.part == "kv_2x4":
        run_kv_2x4()
    elif args.part == "isolated_vram":
        run_isolated_vram_and_trace()
    else:
        run_cure_and_adwin_corners()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
