#!/usr/bin/env python3
"""
Experiment C: PVLDB Systems Anatomy, Long-Horizon 26K Streams, TRUE Sparse Execution,
KV-Cache Amortization, and Accuracy-Throughput-VRAM Pareto Frontier.

Runs in modular sub-parts (`--part micro|long|batch|seeds`) so each runs cleanly
within Colab time budgets with zero post-hoc timing illusions:

  Part 1 (`micro`):
    - TabICLv2 exact stage breakdown (`CPU fit/prep` vs `col_embedder` vs `row_interactor`
      vs `icl_predictor`) across context lengths W in {128, 256, 512, 1024, 2048, 4096, 8192, 16384}
      with peak GPU VRAM (MB) and throughput (rows/s).
    - Native `kv_cache=True` vs `kv_cache=False` evaluation: measures cache build time,
      cached query time, VRAM overhead, and Lazy Context Refresh Amortization (refresh
      every R in {1, 2, 4, 8} batches) on Rialto & Electricity!
    - Cross-engine latency & VRAM scaling comparison: TabICLv2, TabICLv1.1, TabDPT,
      LightGBM, CatBoost, River ARF.

  Part 2 (`long`):
    - 4 diverse REAL long streams (26,000 rows = 1,000 warmup + 100 batches x 250):
        Rialto_Long26k, Electricity_Long26k, Covertype_Long26k, Insects_Reoccurring_Long26k
    - EVERY policy runs in its OWN standalone timed loop (CUDA synchronized, peak VRAM
      reset per policy — ZERO post-hoc time summation!):
        FullGrowing, FIFO_128, FIFO_1024, FIFO_2048, DualFIFO, CURE_Dedup, ADWIN_DegradeOnly,
        MH_Bounded3_Eq, MH_Bounded3_FS, MH_Bounded4_FS, MH_Sparse_Real_M2,
        MH_Full6_Eq, MH_Full6_FS, LGBM_W1024, CatBoost_W1024
    - Reports BOTH full 100-step AND tail 10-step wall-clock latency, P50/P95/P99,
      throughput (rows/sec), and peak GPU VRAM (MB)!

  Part 3 (`batch`):
    - Batch-size sensitivity B in {50, 100, 250, 500} on Rialto, Electricity, Insects_abrupt
      comparing FullGrowing, FIFO_128, DualFIFO, CURE_Dedup, MH_Bounded3_FS, MH_Full6_Eq, MH_Full6_FS.

  Part 4 (`seeds`):
    - 5-seed stochastic stability (TabICL random_state in {0, 1, 2, 3, 4}) on 4 diverse streams
      (Rialto, Electricity, Insects_abrupt, House16H_IID) reporting ALL key policies transparently.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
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
    timed_lgbm_predict_proba,
    timed_tfm_predict_proba,
)
from policies import (
    ADWINResetPolicy,
    CUREPolicy,
    TheoreticalFixedShareAggregator,
    TrueSparseExecutor,
    UniformAggregator,
    select_dualfifo_indices,
    select_fifo_indices,
)
from streams import load_classification_suite

warnings.filterwarnings("ignore")

OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expC"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# PART 1: Internal Stage Breakdown + Native KV-Cache + Scaling Microbenchmark
# ---------------------------------------------------------------------------

def run_part_micro() -> Dict:
    print("=== EXP C PART 1: SYSTEM ANATOMY, STAGE BREAKDOWN & KV-CACHE ===", flush=True)
    from tabicl import TabICLClassifier

    rng = np.random.RandomState(42)
    X_syn = rng.randn(17000, 20).astype(np.float32)
    y_syn = rng.randint(0, 6, 17000)
    X_q = rng.randn(250, 20).astype(np.float32)

    # 1A. Stage-by-stage timing on TabICLv2 across W = 128..16384
    clf = TabICLClassifier(device="cuda", n_estimators=4, verbose=False)
    clf.fit(X_syn[:256], y_syn[:256])
    _ = clf.predict_proba(X_q)
    torch.cuda.synchronize()

    stage_times = {"col_embedder": [], "row_interactor": [], "icl_predictor": []}

    def _attach_stage_hooks(model_obj):
        # Re-attach hooks whenever stateless fit() instantiates a fresh clf.model_
        if getattr(model_obj, "_vldb_hooks_attached", False):
            return
        for key in ["col_embedder", "row_interactor", "icl_predictor"]:
            sub = getattr(model_obj, key, None)
            if sub is None:
                continue
            target_name = "_inference_forward" if hasattr(sub, "_inference_forward") else "forward"
            orig_fn = getattr(sub, target_name)

            def make_wrapper(k, fn):
                def wrapped(*args, **kwargs):
                    torch.cuda.synchronize()
                    t_a = time.perf_counter()
                    out = fn(*args, **kwargs)
                    torch.cuda.synchronize()
                    stage_times[k].append(time.perf_counter() - t_a)
                    return out
                return wrapped

            setattr(sub, target_name, make_wrapper(key, orig_fn))
        model_obj._vldb_hooks_attached = True

    _attach_stage_hooks(clf.model_)

    scaling_rows = []
    for W in [128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        gc.collect()
        torch.cuda.empty_cache()
        reset_peak_vram()

        fit_ms_l, pred_ms_l, col_ms_l, row_ms_l, icl_ms_l = [], [], [], [], []
        for _ in range(3):
            for k in stage_times:
                stage_times[k].clear()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            clf.fit(X_syn[:W], y_syn[:W])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            _attach_stage_hooks(clf.model_)
            _ = clf.predict_proba(X_q)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            fit_ms_l.append((t1 - t0) * 1000.0)
            pred_ms_l.append((t2 - t1) * 1000.0)
            for k in ["col_embedder", "row_interactor", "icl_predictor"]:
                if len(stage_times[k]) == 0:
                    raise RuntimeError(
                        f"Stage profiler hook did not fire for '{k}' at W={W}; "
                        "refusing to record silent 0.0 ms stage timing."
                    )
            col_ms_l.append(sum(stage_times["col_embedder"]) * 1000.0)
            row_ms_l.append(sum(stage_times["row_interactor"]) * 1000.0)
            icl_ms_l.append(sum(stage_times["icl_predictor"]) * 1000.0)

        vram_mb = get_peak_vram_mb()
        tot_ms = float(np.median(fit_ms_l) + np.median(pred_ms_l))
        row = {
            "W": W,
            "fit_cpu_ms": float(np.median(fit_ms_l)),
            "pred_total_ms": float(np.median(pred_ms_l)),
            "col_embed_ms": float(np.median(col_ms_l)),
            "row_interact_ms": float(np.median(row_ms_l)),
            "icl_pred_ms": float(np.median(icl_ms_l)),
            "total_step_ms": tot_ms,
            "throughput_rows_per_s": float(250.0 / (tot_ms / 1000.0)),
            "peak_vram_mb": float(vram_mb),
        }
        scaling_rows.append(row)
        print(
            f"  [SCALE] W={W:5d} | fit={row['fit_cpu_ms']:6.1f}ms | pred={row['pred_total_ms']:6.1f}ms "
            f"(col={row['col_embed_ms']:5.1f}, row={row['row_interact_ms']:5.1f}, icl={row['icl_pred_ms']:5.1f}) "
            f"| tot={tot_ms:7.1f}ms | VRAM={vram_mb:6.1f}MB",
            flush=True,
        )

    # (Stage hooks were attached to ephemeral clf.model_ instances replaced by stateless fit())

    # 1B. Native TabICLv2 kv_cache=True vs kv_cache=False Microbenchmark
    print("\n--- 1B. Native TabICLv2 kv_cache=True vs False ---", flush=True)
    kv_rows = []
    for W in [512, 2048, 8192]:
        row_kv = {"W": W}
        for kv_mode in [False, True]:
            gc.collect()
            torch.cuda.empty_cache()
            reset_peak_vram()
            c_kv = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=kv_mode, verbose=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c_kv.fit(X_syn[:W], y_syn[:W])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            p1 = c_kv.predict_proba(X_q)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            p2 = c_kv.predict_proba(X_q)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            vram = get_peak_vram_mb()
            tag = "kv_on" if kv_mode else "kv_off"
            row_kv[tag] = {
                "fit_ms": float((t1 - t0) * 1000.0),
                "pred1_ms": float((t2 - t1) * 1000.0),
                "pred2_ms": float((t3 - t2) * 1000.0),
                "peak_vram_mb": float(vram),
                "max_prob_diff_self": float(np.max(np.abs(p1 - p2))),
            }
            del c_kv
        kv_rows.append(row_kv)
        print(
            f"  [KV] W={W:5d} | OFF: fit={row_kv['kv_off']['fit_ms']:.0f}ms pred={row_kv['kv_off']['pred2_ms']:.0f}ms ({row_kv['kv_off']['peak_vram_mb']:.0f}MB) "
            f"| ON: fit={row_kv['kv_on']['fit_ms']:.0f}ms pred={row_kv['kv_on']['pred2_ms']:.0f}ms ({row_kv['kv_on']['peak_vram_mb']:.0f}MB)",
            flush=True,
        )

    # 1C. Lazy Refresh Amortization with kv_cache=True on REAL Streams (Rialto & Electricity)
    print("\n--- 1C. Lazy Context Refresh Amortization (R in {1, 2, 4, 8} batches) ---", flush=True)
    lazy_streams = load_classification_suite(max_n=7000, warmup=1000, subset=["Rialto", "Electricity"])
    lazy_results = {}
    for st in lazy_streams:
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = 24
        lazy_results[st["name"]] = {}
        for pol_name, win in [("FullGrowing", None), ("FIFO_1024", 1024)]:
            lazy_results[st["name"]][pol_name] = {}
            for R in [1, 2, 4, 8]:
                c_kv = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=(R > 1), verbose=False)
                preds, times = [], []
                yt_l = []
                for step in range(n_steps):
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
                    # Map classes cleanly
                    out = np.full((len(Xc), C), 1e-5, dtype=np.float64)
                    for ci, cl in enumerate(getattr(c_kv, "classes_", range(C))):
                        if ci < raw.shape[1] and int(cl) < C:
                            out[:, int(cl)] = raw[:, ci]
                    out /= (out.sum(axis=1, keepdims=True) + 1e-12)
                    preds.append(out)
                    times.append(t1 - t0)
                m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
                lat = summarize_latency_stats(times, 250)
                lazy_results[st["name"]][pol_name][f"R{R}"] = {"metrics": m, "latency": lat}
                print(
                    f"  [LAZY] {st['name']:12s} {pol_name:11s} R={R} | Acc={m['acc']:.4f} NLL={m['nll']:.4f} | mean={lat['mean_ms']:6.1f}ms ({lat['throughput_rows_per_s']:.0f} rows/s)",
                    flush=True,
                )
                del c_kv

    out = {"scaling_stages": scaling_rows, "kv_cache_micro": kv_rows, "lazy_refresh_real": lazy_results}
    (OUT_DIR / "expC_part1_micro.json").write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# PART 2: 26K Long-Horizon Real Streams with TRUE Standalone End-to-End Timing
# ---------------------------------------------------------------------------

def run_standalone_policy_long(
    policy_name: str,
    X: np.ndarray,
    y: np.ndarray,
    C: int,
    warmup: int,
    batch_size: int,
    n_steps: int,
    tfm_clf,
) -> Dict:
    """
    Execute ONE policy completely standalone in its own loop with CUDA-synchronized
    step timing and peak GPU VRAM measurement (ZERO post-hoc timing illusions!).
    """
    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    preds = []
    step_times = []
    ctx_rows_per_step = []
    y_all = []

    cure = None
    adwin = None
    agg = None
    sparse = None

    if policy_name == "CURE_Dedup":
        cure = CUREPolicy(budget=1024, recent_keep=256, legacy_allow_dups=False)
        cure.init_warmup(X[:warmup], y[:warmup])
    elif policy_name == "ADWIN_DegradeOnly":
        adwin = ADWINResetPolicy(delta=0.002, reset_keep=256, degrade_only=True)
    elif policy_name == "MH_Bounded3_Eq":
        windows = [128, 512, 2048]
        agg = UniformAggregator(3)
    elif policy_name == "MH_Bounded3_FS":
        windows = [128, 512, 2048]
        agg = TheoreticalFixedShareAggregator(3, alpha=0.04, eta=1.0)
    elif policy_name == "MH_Bounded4_FS":
        windows = [128, 256, 1024, 2048]
        agg = TheoreticalFixedShareAggregator(4, alpha=0.04, eta=1.0)
    elif policy_name == "MH_Full6_Eq":
        windows = [128, 256, 512, 1024, 2048, None]
        agg = UniformAggregator(6)
    elif policy_name == "MH_Full6_FS":
        windows = [128, 256, 512, 1024, 2048, None]
        agg = TheoreticalFixedShareAggregator(6, alpha=0.04, eta=1.0)
    elif policy_name == "MH_Sparse_Real_M2":
        windows = [128, 256, 512, 1024, 2048, None]
        sparse = TrueSparseExecutor(n_experts=6, top_m=2, probe_period=2, alpha=0.04, eta=1.0)

    for step in range(n_steps):
        s = warmup + step * batch_size
        e = s + batch_size
        Xh, yh = X[:s], y[:s]
        Xc, yc = X[s:e], y[s:e]
        y_all.append(yc)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if policy_name == "FullGrowing":
            idx = select_fifo_indices(s, None)
            pr, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
            rows_used = len(idx)
        elif policy_name.startswith("FIFO_"):
            w = int(policy_name.split("_")[1])
            idx = select_fifo_indices(s, w)
            pr, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
            rows_used = len(idx)
        elif policy_name == "DualFIFO":
            idx = select_dualfifo_indices(yh, budget=1024, short_frac=0.5)
            pr, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
            rows_used = len(idx)
        elif policy_name == "CURE_Dedup":
            idx = cure.get_context_indices(s)
            pr, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
            cure.update(X[:e], y[:e], s, e, pr)
            rows_used = len(idx)
        elif policy_name == "ADWIN_DegradeOnly":
            idx = adwin.get_context_indices(s)
            pr, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
            adwin.update(yc, pr, e)
            rows_used = len(idx)
        elif policy_name in ("MH_Bounded3_Eq", "MH_Bounded3_FS", "MH_Bounded4_FS", "MH_Full6_Eq", "MH_Full6_FS"):
            p_list, losses, rows_used = [], [], 0
            for w in windows:
                idx = select_fifo_indices(s, w)
                pk, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
                p_list.append(pk)
                losses.append(batch_nll(yc, pk, C))
                rows_used += len(idx)
            pr = agg.predict_proba(p_list)
            agg.update(np.asarray(losses))
        elif policy_name == "MH_Sparse_Real_M2":
            # TRUE PRE-EXECUTION SPARSE SELECTION: run ONLY pred_ids (+ optional probe_id)!
            pred_ids, probe_id = sparse.plan_step()
            exec_ids = list(pred_ids) + ([probe_id] if probe_id is not None else [])
            probs_by_id, obs_losses, rows_used = {}, {}, 0
            for eid in exec_ids:
                idx = select_fifo_indices(s, windows[eid])
                pk, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
                probs_by_id[eid] = pk
                obs_losses[eid] = batch_nll(yc, pk, C)
                rows_used += len(idx)
            # Prediction strictly uses ONLY pred_ids (probe_id excluded!)
            pr = sparse.predict_proba(pred_ids, probs_by_id)
            sparse.update(obs_losses)
        elif policy_name == "LGBM_W1024":
            idx = select_fifo_indices(s, 1024)
            pr, _ = timed_lgbm_predict_proba(Xh[idx], yh[idx], Xc, C, seed=42)
            rows_used = len(idx)
        elif policy_name == "CatBoost_W1024":
            idx = select_fifo_indices(s, 1024)
            pr, _ = timed_catboost_predict_proba(Xh[idx], yh[idx], Xc, C, seed=42)
            rows_used = len(idx)
        else:
            raise ValueError(policy_name)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        preds.append(pr)
        step_times.append(t1 - t0)
        ctx_rows_per_step.append(int(rows_used))
        if n_steps >= 50 and ((step + 1) % 25 == 0):
            print(f"      [{policy_name}] step {step+1}/{n_steps} ({sum(step_times):.1f}s)", flush=True)

    peak_vram = get_peak_vram_mb()
    yt = np.concatenate(y_all)
    m = evaluate_classification(yt, np.vstack(preds), C)
    lat = summarize_latency_stats(step_times, batch_size)
    lat["tail10_mean_ms"] = float(np.mean(step_times[-10:]) * 1000.0)
    lat["first10_mean_ms"] = float(np.mean(step_times[:10]) * 1000.0)
    lat["peak_vram_mb"] = float(peak_vram)
    lat["mean_ctx_rows"] = float(np.mean(ctx_rows_per_step))
    lat["tail10_ctx_rows"] = float(np.mean(ctx_rows_per_step[-10:]))

    extra = {}
    if cure is not None:
        extra["cure_max_dups"] = int(max(cure.duplicate_counts))
    if adwin is not None:
        extra["adwin_resets"] = int(adwin.n_resets)
    return {
        "metrics": m,
        "latency": lat,
        "step_times_s": [round(x, 4) for x in step_times],
        "extra": extra,
    }


def run_part_long(stream_name: str) -> Dict:
    print(f"=== EXP C PART 2 (LONG 26K TRUE END-TO-END): {stream_name} ===", flush=True)
    out_path = OUT_DIR / f"expC_long26k_{stream_name}.json"
    if out_path.exists():
        print(f"  [CACHED] {out_path}", flush=True)
        return json.loads(out_path.read_text())

    streams = load_classification_suite(max_n=26000, warmup=1000, subset=[stream_name])
    st = streams[0]
    X, y, C = st["X"], st["y"], st["n_classes"]
    n_steps = min(100, (len(y) - 1000) // 250)

    clf, prov = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")
    # Warmup GPU once before any timing
    clf.fit(X[:256], y[:256])
    _ = clf.predict_proba(X[256:506])
    torch.cuda.synchronize()

    policies = [
        "FullGrowing",
        "FIFO_128",
        "FIFO_1024",
        "FIFO_2048",
        "DualFIFO",
        "CURE_Dedup",
        "ADWIN_DegradeOnly",
        "MH_Bounded3_Eq",
        "MH_Bounded3_FS",
        "MH_Bounded4_FS",
        "MH_Sparse_Real_M2",
        "MH_Full6_Eq",
        "MH_Full6_FS",
        "LGBM_W1024",
        "CatBoost_W1024",
    ]
    res_map = {}
    for p in policies:
        r = run_standalone_policy_long(p, X, y, C, 1000, 250, n_steps, clf)
        res_map[p] = r
        m, l = r["metrics"], r["latency"]
        print(
            f"  [{stream_name[:12]:12s}] {p:18s} | Acc={m['acc']:.4f} NLL={m['nll']:.4f} | "
            f"tot={l['total_s']:6.1f}s mean={l['mean_ms']:6.0f}ms tail10={l['tail10_mean_ms']:6.0f}ms "
            f"P95={l['p95_ms']:6.0f}ms VRAM={l['peak_vram_mb']:6.0f}MB ({l['throughput_rows_per_s']:.0f} r/s)",
            flush=True,
        )

    out = {
        "stream": stream_name,
        "n_samples": int(len(y)),
        "n_steps": n_steps,
        "n_test_rows": int(n_steps * 250),
        "tfm_provenance": prov,
        "policies": res_map,
    }
    out_path.write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# PART 3: Batch-Size Sensitivity (B in {50, 100, 250, 500})
# ---------------------------------------------------------------------------

def run_part_batch() -> Dict:
    print("=== EXP C PART 3: BATCH-SIZE SENSITIVITY ===", flush=True)
    clf, _ = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")
    streams = load_classification_suite(max_n=7000, warmup=1000, subset=["Rialto", "Electricity", "Insects_abrupt"])
    out = {}
    for st in streams:
        X, y, C = st["X"], st["y"], st["n_classes"]
        out[st["name"]] = {}
        for B in [50, 100, 250, 500]:
            # Fixed test horizon = 3000 rows so all B values evaluate identical test samples!
            n_steps = 3000 // B
            out[st["name"]][f"B{B}"] = {}
            for p in ["FullGrowing", "FIFO_128", "FIFO_1024", "DualFIFO", "CURE_Dedup", "MH_Bounded3_FS", "MH_Full6_Eq", "MH_Full6_FS"]:
                r = run_standalone_policy_long(p, X, y, C, 1000, B, n_steps, clf)
                out[st["name"]][f"B{B}"][p] = {"metrics": r["metrics"], "latency": r["latency"]}
            bmap = out[st["name"]][f"B{B}"]
            print(
                f"  [BATCH] {st['name']:15s} B={B:3d} ({n_steps:2d} steps) | "
                f"Full={bmap['FullGrowing']['metrics']['acc']:.4f} W128={bmap['FIFO_128']['metrics']['acc']:.4f} "
                f"CURE={bmap['CURE_Dedup']['metrics']['acc']:.4f} B3-FS={bmap['MH_Bounded3_FS']['metrics']['acc']:.4f} "
                f"MH6-Eq={bmap['MH_Full6_Eq']['metrics']['acc']:.4f} MH6-FS={bmap['MH_Full6_FS']['metrics']['acc']:.4f}",
                flush=True,
            )
    (OUT_DIR / "expC_part3_batch_size.json").write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# PART 4: 5-Seed Stability Across Diverse Real Streams (All Policies Included!)
# ---------------------------------------------------------------------------

def run_part_seeds() -> Dict:
    print("=== EXP C PART 4: 5-SEED STABILITY ===", flush=True)
    from tabicl import TabICLClassifier
    streams = load_classification_suite(max_n=7000, warmup=1000, subset=["Rialto", "Electricity", "Insects_abrupt", "House16H_IID"])
    out = {}
    for st in streams:
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = 24
        per_seed = {p: [] for p in [
            "FullGrowing", "FIFO_128", "FIFO_1024", "DualFIFO", "CURE_Dedup",
            "MH_Bounded3_FS", "MH_Full6_Eq", "MH_Full6_FS", "CatBoost_W1024",
        ]}
        for seed in [0, 1, 2, 3, 4]:
            clf = TabICLClassifier(device="cuda", n_estimators=4, random_state=seed, verbose=False)
            for p in per_seed:
                if p == "CatBoost_W1024":
                    preds, y_all = [], []
                    for step in range(n_steps):
                        s = 1000 + step * 250
                        idx = select_fifo_indices(s, 1024)
                        pr, _ = timed_catboost_predict_proba(X[:s][idx], y[:s][idx], X[s:s+250], C, seed=seed)
                        preds.append(pr); y_all.append(y[s:s+250])
                    m = evaluate_classification(np.concatenate(y_all), np.vstack(preds), C)
                else:
                    r = run_standalone_policy_long(p, X, y, C, 1000, 250, n_steps, clf)
                    m = r["metrics"]
                per_seed[p].append(m)
            del clf
        agg = {}
        for p, mlist in per_seed.items():
            agg[p] = {
                "acc_mean": float(np.mean([m["acc"] for m in mlist])),
                "acc_std": float(np.std([m["acc"] for m in mlist], ddof=1)),
                "nll_mean": float(np.mean([m["nll"] for m in mlist])),
                "nll_std": float(np.std([m["nll"] for m in mlist], ddof=1)),
                "seeds": mlist,
            }
        out[st["name"]] = agg
        print(
            f"  [5-SEED] {st['name']:16s} | Full={agg['FullGrowing']['acc_mean']:.4f}±{agg['FullGrowing']['acc_std']:.4f} "
            f"| B3-FS={agg['MH_Bounded3_FS']['acc_mean']:.4f}±{agg['MH_Bounded3_FS']['acc_std']:.4f} "
            f"| MH6-Eq={agg['MH_Full6_Eq']['acc_mean']:.4f}±{agg['MH_Full6_Eq']['acc_std']:.4f} "
            f"| MH6-FS={agg['MH_Full6_FS']['acc_mean']:.4f}±{agg['MH_Full6_FS']['acc_std']:.4f}",
            flush=True,
        )
    (OUT_DIR / "expC_part4_5seed.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, required=True, choices=["micro", "long", "batch", "seeds"])
    parser.add_argument("--stream", type=str, default="Rialto")
    args = parser.parse_args()

    if args.part == "micro":
        run_part_micro()
    elif args.part == "long":
        run_part_long(args.stream)
    elif args.part == "batch":
        run_part_batch()
    elif args.part == "seeds":
        run_part_seeds()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
