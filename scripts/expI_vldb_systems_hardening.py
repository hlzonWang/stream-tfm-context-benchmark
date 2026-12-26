#!/usr/bin/env python3
"""
Experiment I: VLDB EA&B Systems Hardening & Additional Baselines (Resolving M4, M5, M6, S4, §7.1, §7.2).

Four self-contained, checkpointed parts:
  1. `env_prof` (M4 + S4):
     - Exact host hardware & software specs (CPU model, vCPUs, RAM, GPU driver, CUDA, OMP threads).
     - Detailed torch.profiler + cProfile decomposition inside TabICLv2.fit() at W in {128, 1024, 8192}:
       separating CUDA kernels, CUDA memcpy, CUDA sync, PyTorch CPU ops, and Python/sklearn preprocessing.
  2. `diffkv_grid` (§7.1):
     - Cutoff W_cut in {256, 512, 1024} x Refresh R in {2, 4, 8} grid for MH6-FS on slow-drift Rialto
       and fast-drift EEG_Eye_State (plus Bounded3-FS R in {2, 4, 8} at W_cut=512), using repaired
       no-unused-handle execution.
  3. `srp_cat` (M5 + M6):
     - River SRP (Streaming Random Patches, 10 models) across ALL 22 classification streams (strictly causal).
     - Native-categorical CatBoost (iterations=150 & 500 with true cat_features) on all 6 categorical streams.
     - Model-free workload drift characterization (early-vs-late class-prior JS divergence & mean feature shift)
       across all 22 streams (independent of TFM performance, eliminating circular drift definitions).
  4. `stress300` (§7.2):
     - 300-batch (76,000 contiguous stride=1 rows) bounded-memory stress test on Airlines comparing
       Bounded3-FS, FIFO-2048, and CatBoost-W1024: true p50/p95/p99 latency, peak GPU VRAM, and CPU RSS trajectory.
"""

from __future__ import annotations

import argparse
import cProfile
import gc
import io
import json
import os
import platform
import pstats
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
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
from policies import TheoreticalFixedShareAggregator, select_fifo_indices
from streams import (
    _chronological_cap_idx,
    load_classification_suite,
    load_openml_classification_stream,
)

warnings.filterwarnings("ignore")

OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expI"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _atomic_save(path: Path, obj: Dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _get_rss_mb() -> float:
    """Current process resident set size (MiB) from /proc/self/status (Linux)."""
    try:
        for ln in Path("/proc/self/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                return float(ln.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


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
# PART 1: Host Specs + Detailed fit() CPU / Memcpy / Sync / cProfile Breakdown
# ---------------------------------------------------------------------------

def run_env_prof():
    print("\n=== EXP I PART 1: HOST SPECS + DETAILED fit() PROFILING BREAKDOWN ===", flush=True)
    out_path = OUT_DIR / "expI_part1_env_and_fit_breakdown.json"

    cpu_model = "unknown"
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    ram_gib = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                ram_gib = float(ln.split()[1]) / (1024.0 * 1024.0)
                break
    except Exception:
        pass

    driver_ver = "unknown"
    try:
        driver_ver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception:
        pass

    env_info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_model": cpu_model,
        "vcpus": os.cpu_count(),
        "ram_gib": round(ram_gib, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "cuda_version": torch.version.cuda,
        "gpu_driver": driver_ver,
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", "unset"),
    }
    print("  [ENV]", json.dumps(env_info), flush=True)

    from tabicl import TabICLClassifier
    rng = np.random.RandomState(42)
    X_syn = rng.randn(9000, 20).astype(np.float32)
    y_syn = rng.randint(0, 6, 9000)
    X_q = rng.randn(250, 20).astype(np.float32)

    clf = TabICLClassifier(device="cuda", n_estimators=4, verbose=False)
    clf.fit(X_syn[:256], y_syn[:256])
    _ = clf.predict_proba(X_q)
    torch.cuda.synchronize()

    breakdown_rows = []
    for W in [128, 1024, 8192]:
        # 1) Detailed torch.profiler breakdown (mean over 3 reps after warmup)
        fit_walls, cuda_kern_ms_l, cuda_memcpy_ms_l, cuda_sync_ms_l, torch_cpu_ms_l = [], [], [], [], []
        for _ in range(3):
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            ) as pf:
                t0 = time.perf_counter()
                clf.fit(X_syn[:W], y_syn[:W])
                torch.cuda.synchronize()
                fit_walls.append((time.perf_counter() - t0) * 1000.0)
            evts = pf.key_averages()
            ck = 0.0
            cm = 0.0
            cs = 0.0
            tcpu = 0.0
            for e in evts:
                kname = e.key.lower()
                dev_t = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)) / 1000.0
                cpu_t = e.self_cpu_time_total / 1000.0
                tcpu += cpu_t
                if "memcpy" in kname or "memset" in kname or "copy_" in kname:
                    cm += dev_t
                elif "synchronize" in kname or "wait" in kname:
                    cs += cpu_t
                else:
                    ck += dev_t
            cuda_kern_ms_l.append(ck)
            cuda_memcpy_ms_l.append(cm)
            cuda_sync_ms_l.append(cs)
            torch_cpu_ms_l.append(tcpu)

        # 2) Python cProfile inside fit() (captures exact sklearn/numpy/tabicl host functions!)
        pr = cProfile.Profile()
        torch.cuda.synchronize()
        t_cp0 = time.perf_counter()
        pr.enable()
        clf.fit(X_syn[:W], y_syn[:W])
        torch.cuda.synchronize()
        pr.disable()
        cp_wall_ms = (time.perf_counter() - t_cp0) * 1000.0

        s_io = io.StringIO()
        ps = pstats.Stats(pr, stream=s_io).sort_stats("tottime")
        top_funcs = []
        for func, stat in list(ps.stats.items()):
            # stat = (cc, nc, tt, ct, callers)
            top_funcs.append((stat[2] * 1000.0, stat[3] * 1000.0, f"{Path(func[0]).name}:{func[1]}({func[2]})"))
        top_funcs.sort(key=lambda x: -x[0])
        top_self = [{"self_ms": round(t, 2), "cum_ms": round(c, 2), "func": f} for t, c, f in top_funcs[:8]]

        # Also sort by cumulative time on tabicl/sklearn modules
        top_cum_mods = sorted(
            [x for x in top_funcs if any(k in x[2].lower() for k in ("preprocess", "ensemble", "transform", "encode", "tabicl", "classifier", "fit"))],
            key=lambda x: -x[1],
        )[:8]
        top_cum = [{"self_ms": round(t, 2), "cum_ms": round(c, 2), "func": f} for t, c, f in top_cum_mods]

        row = {
            "W": W,
            "fit_wall_ms_mean3": float(np.mean(fit_walls)),
            "cuda_kernel_ms_mean3": float(np.mean(cuda_kern_ms_l)),
            "cuda_memcpy_ms_mean3": float(np.mean(cuda_memcpy_ms_l)),
            "cuda_sync_cpu_ms_mean3": float(np.mean(cuda_sync_ms_l)),
            "torch_cpu_ops_ms_mean3": float(np.mean(torch_cpu_ms_l)),
            "non_torch_python_ms_est": float(max(0.0, np.mean(fit_walls) - np.mean(torch_cpu_ms_l))),
            "cprofile_wall_ms": float(cp_wall_ms),
            "cprofile_top_self": top_self,
            "cprofile_top_cum_fit": top_cum,
        }
        breakdown_rows.append(row)
        print(
            f"  [FIT-BREAKDOWN] W={W:4d} | wall={row['fit_wall_ms_mean3']:6.1f}ms | "
            f"cuda_kern={row['cuda_kernel_ms_mean3']:5.1f}ms memcpy={row['cuda_memcpy_ms_mean3']:4.1f}ms "
            f"sync={row['cuda_sync_cpu_ms_mean3']:4.1f}ms torch_cpu={row['torch_cpu_ops_ms_mean3']:5.1f}ms "
            f"py_orch~={row['non_torch_python_ms_est']:5.1f}ms",
            flush=True,
        )
        print(f"    top cProfile self: {top_self[:3]}", flush=True)

    del clf
    gc.collect()
    torch.cuda.empty_cache()
    _atomic_save(out_path, {"host_env": env_info, "fit_breakdown": breakdown_rows})
    print("=== EXP I PART 1 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# PART 2: DiffKV Cutoff (W_cut in {256, 512, 1024}) x Refresh (R in {2, 4, 8})
# ---------------------------------------------------------------------------

def _run_diffkv_cfg(X: np.ndarray, y: np.ndarray, C: int, windows: List[Optional[int]], w_cut: int, R: int, n_steps: int = 24) -> Dict:
    from tabicl import TabICLClassifier

    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()

    K = len(windows)
    agg = TheoreticalFixedShareAggregator(K, alpha=0.04, eta=1.0)

    is_cached = [(w is None) or (w > w_cut) for w in windows]
    needs_eager = any(not c for c in is_cached)
    shared_eager = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=False, random_state=42, verbose=False) if needs_eager else None
    expert_clfs: Dict[int, TabICLClassifier] = {}
    for k, cached in enumerate(is_cached):
        if cached:
            expert_clfs[k] = TabICLClassifier(device="cuda", n_estimators=4, kv_cache=True, random_state=42, verbose=False)

    # Warmup active handle without adding unused handle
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
    lat["n_cached_experts"] = int(sum(is_cached))

    del shared_eager, expert_clfs
    gc.collect()
    torch.cuda.empty_cache()
    return {"metrics": m, "latency": lat}


def run_diffkv_grid():
    print("\n=== EXP I PART 2: DIFFKV THRESHOLD (W_cut) x REFRESH (R) ABLATION GRID ===", flush=True)
    out_path = OUT_DIR / "expI_part2_diffkv_grid.json"
    out: Dict = json.loads(out_path.read_text()) if out_path.exists() else {"mh6_grid": {}, "bounded3_R_sweep": {}}

    streams = load_classification_suite(max_n=7000, warmup=1000, subset=["Rialto", "EEG_Eye_State"])
    mh6_wins = [128, 256, 512, 1024, 2048, None]
    b3_wins = [128, 512, 2048]

    for st in streams:
        nm = st["name"]
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = (len(y) - 1000) // 250

        out["mh6_grid"].setdefault(nm, {})
        # Also include clean eager baseline and clean uniform R=4 (no unused eager handle!)
        configs = [("eager_R1", 999999, 1), ("unif_clean_R4", 0, 4)]
        for wc in [256, 512, 1024]:
            for R in [2, 4, 8]:
                configs.append((f"Wcut{wc}_R{R}", wc, R))

        for tag, wc, R in configs:
            if tag in out["mh6_grid"][nm]:
                continue
            res = _run_diffkv_cfg(X, y, C, mh6_wins, wc, R, n_steps=n_steps)
            out["mh6_grid"][nm][tag] = res
            print(
                f"  [DIFFKV-MH6] {nm:14s} {tag:14s} | Acc={res['metrics']['acc']:.4f} NLL={res['metrics']['nll']:.4f} | "
                f"thr={res['latency']['throughput_rows_per_s']:6.1f} r/s VRAM={res['latency']['peak_vram_gib']:.2f}G (cached={res['latency']['n_cached_experts']})",
                flush=True,
            )
            _atomic_save(out_path, out)

        out["bounded3_R_sweep"].setdefault(nm, {})
        for tag, wc, R in [("eager_R1", 999999, 1), ("unif_clean_R4", 0, 4), ("Wcut512_R2", 512, 2), ("Wcut512_R4", 512, 4), ("Wcut512_R8", 512, 8)]:
            if tag in out["bounded3_R_sweep"][nm]:
                continue
            res = _run_diffkv_cfg(X, y, C, b3_wins, wc, R, n_steps=n_steps)
            out["bounded3_R_sweep"][nm][tag] = res
            print(
                f"  [DIFFKV-B3 ] {nm:14s} {tag:14s} | Acc={res['metrics']['acc']:.4f} NLL={res['metrics']['nll']:.4f} | "
                f"thr={res['latency']['throughput_rows_per_s']:6.1f} r/s VRAM={res['latency']['peak_vram_gib']:.2f}G",
                flush=True,
            )
            _atomic_save(out_path, out)

    print("=== EXP I PART 2 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# PART 3: River-SRP (All 22 Streams) + Native-Cat CatBoost + Model-Free Drift Stats
# ---------------------------------------------------------------------------

def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64) + 1e-12
    q = np.asarray(q, dtype=np.float64) + 1e-12
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def run_srp_cat():
    print("\n=== EXP I PART 3: RIVER-SRP (22 STREAMS) + NATIVE-CAT CATBOOST + MODEL-FREE DRIFT ===", flush=True)
    out_path = OUT_DIR / "expI_part3_srp_nativecat_drift.json"
    out: Dict = json.loads(out_path.read_text()) if out_path.exists() else {
        "river_srp_22_streams": {},
        "model_free_drift_22_streams": {},
        "catboost_native_cat_6_streams": {},
    }

    from river.ensemble import SRPClassifier

    all_streams = load_classification_suite(max_n=7000, warmup=1000)

    # 3A: Model-free drift stats & River SRP across all 22 streams
    for st in all_streams:
        nm = st["name"]
        X, y, C = st["X"], st["y"], st["n_classes"]
        n_steps = (len(y) - 1000) // 250

        if nm not in out["model_free_drift_22_streams"]:
            # Split test horizon into first half vs second half (completely independent of any ML model!)
            X_test = X[1000 : 1000 + n_steps * 250]
            y_test = y[1000 : 1000 + n_steps * 250]
            mid = len(y_test) // 2
            X_w = X[:1000].astype(np.float64)
            mu_w = X_w.mean(axis=0)
            sd_w = X_w.std(axis=0) + 1e-6
            z1 = (X_test[:mid].astype(np.float64) - mu_w) / sd_w
            z2 = (X_test[mid:].astype(np.float64) - mu_w) / sd_w
            # Mean absolute standardized feature mean shift & max feature shift
            feat_mean_shift = float(np.mean(np.abs(z2.mean(axis=0) - z1.mean(axis=0))))
            feat_max_shift = float(np.max(np.abs(z2.mean(axis=0) - z1.mean(axis=0))))
            p1 = np.bincount(y_test[:mid], minlength=C).astype(np.float64)
            p2 = np.bincount(y_test[mid:], minlength=C).astype(np.float64)
            prior_js = _js_divergence(p1, p2)
            # Also batch-to-batch max class-prior L1 shift
            b_priors = np.array([
                np.bincount(y_test[b * 250 : (b + 1) * 250], minlength=C) / 250.0
                for b in range(n_steps)
            ])
            max_batch_prior_tv = float(0.5 * np.max(np.sum(np.abs(b_priors - b_priors[0:1]), axis=1)))
            out["model_free_drift_22_streams"][nm] = {
                "group": st["group"],
                "cap_mode": st["cap_mode"],
                "mean_std_feature_shift": feat_mean_shift,
                "max_std_feature_shift": feat_max_shift,
                "half_prior_js_nats": prior_js,
                "max_batch_prior_tv": max_batch_prior_tv,
            }

        if nm not in out["river_srp_22_streams"]:
            t0 = time.perf_counter()
            srp = SRPClassifier(n_models=10, seed=42)
            # Warmup on first 1,000 rows strictly causally
            D = X.shape[1]
            keys = [f"f{j}" for j in range(D)]
            for i in range(1000):
                srp.learn_one(dict(zip(keys, X[i].tolist())), int(y[i]))
            preds, yt_l = [], []
            for step in range(n_steps):
                s = 1000 + step * 250
                e = s + 250
                p_batch = np.full((250, C), 1e-5, dtype=np.float64)
                for idx_local, i in enumerate(range(s, e)):
                    xd = dict(zip(keys, X[i].tolist()))
                    pd_map = srp.predict_proba_one(xd)
                    if pd_map:
                        for cl, prob in pd_map.items():
                            ci = int(cl)
                            if 0 <= ci < C:
                                p_batch[idx_local, ci] = float(prob)
                    p_batch[idx_local] /= (p_batch[idx_local].sum() + 1e-12)
                p_batch = np.clip(p_batch, 1e-5, 1.0 - 1e-5)
                p_batch /= (p_batch.sum(axis=1, keepdims=True) + 1e-12)
                preds.append(p_batch)
                yt_l.append(y[s:e])
                # Reveal labels AFTER predicting batch
                for i in range(s, e):
                    srp.learn_one(dict(zip(keys, X[i].tolist())), int(y[i]))
            m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
            dt = time.perf_counter() - t0
            out["river_srp_22_streams"][nm] = {"group": st["group"], "is_iid": st["is_iid"], "metrics": m, "wall_s": float(dt)}
            print(f"  [RIVER-SRP] {nm:32s} | Acc={m['acc']:.4f} NLL={m['nll']:.4f} ({dt:.1f}s)", flush=True)
            _atomic_save(out_path, out)

    # 3B: Native-categorical CatBoost (150 & 500 trees) on all 6 categorical OpenML streams
    from catboost import CatBoostClassifier
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import LabelEncoder

    cat_specs = [
        ("Airlines", 1169, "stride"),
        ("Bank_Marketing", 1461, "prefix"),
        ("Covertype", 180, "stride"),
        ("Electricity", 151, "prefix"),
        ("Nomao", 1486, "stride"),
        ("Phishing", 4534, "prefix"),
    ]
    for nm, oid, cap_mode in cat_specs:
        if nm in out["catboost_native_cat_6_streams"]:
            continue
        bunch = fetch_openml(data_id=oid, as_frame=True, parser="auto")
        X_df = bunch.data.copy()
        y_raw = bunch.target.to_numpy()
        idx = _chronological_cap_idx(len(y_raw), max_n=7000, mode=cap_mode)
        X_sub = X_df.iloc[idx].reset_index(drop=True)
        y_sub = y_raw[idx]
        le = LabelEncoder()
        y_enc = le.fit_transform(y_sub).astype(np.int64)
        C = int(len(le.classes_))

        cat_cols = []
        X_clean = pd.DataFrame(index=X_sub.index)
        for ci, col in enumerate(X_sub.columns):
            ser = X_sub[col]
            if pd.api.types.is_numeric_dtype(ser) and not pd.api.types.is_bool_dtype(ser):
                med = float(pd.to_numeric(ser.iloc[:1000], errors="coerce").median())
                if not np.isfinite(med):
                    med = 0.0
                X_clean[col] = pd.to_numeric(ser, errors="coerce").fillna(med).astype(np.float32)
            else:
                cat_cols.append(ci)
                X_clean[col] = ser.astype(str).fillna("__NA__")

        res_st = {"n_cat_cols": len(cat_cols)}
        for n_iter in [150, 500]:
            t0 = time.perf_counter()
            preds, yt_l = [], []
            n_steps = (len(y_enc) - 1000) // 250
            for step in range(n_steps):
                s = 1000 + step * 250
                e = s + 250
                cb = CatBoostClassifier(
                    iterations=n_iter, depth=6, learning_rate=0.1,
                    random_seed=42, verbose=False, thread_count=4,
                    loss_function=("Logloss" if C == 2 else "MultiClass"),
                )
                cb.fit(X_clean.iloc[:s], y_enc[:s], cat_features=cat_cols)
                raw = cb.predict_proba(X_clean.iloc[s:e])
                preds.append(_norm_probs_exact(raw, cb.classes_, C))
                yt_l.append(y_enc[s:e])
            m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
            res_st[f"Full_NativeCat_iter{n_iter}"] = {"metrics": m, "wall_s": float(time.perf_counter() - t0)}
            print(
                f"  [CB-NATCAT] {nm:15s} iter={n_iter:3d} (cats={len(cat_cols):2d}) | Acc={m['acc']:.4f} NLL={m['nll']:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        out["catboost_native_cat_6_streams"][nm] = res_st
        _atomic_save(out_path, out)

    print("=== EXP I PART 3 COMPLETE ===", flush=True)


# ---------------------------------------------------------------------------
# PART 4: 300-Batch (76K-Row) Bounded Stress Test (p50/p95/p99 + VRAM + CPU RSS)
# ---------------------------------------------------------------------------

def run_stress300():
    print("\n=== EXP I PART 4: 300-BATCH (76K CONTIGUOUS) BOUNDED STRESS TEST ===", flush=True)
    out_path = OUT_DIR / "expI_part4_stress300_airlines.json"
    out: Dict = json.loads(out_path.read_text()) if out_path.exists() else {"stream": "Airlines_76K_prefix", "policies": {}}

    st = load_openml_classification_stream("Airlines", 1169, "flight_schedule", False, 76000, "prefix", 42, 1000)
    X, y, C = st["X"], st["y"], st["n_classes"]
    n_steps = (len(y) - 1000) // 250  # 300 batches = 75,000 test rows
    print(f"  [STRESS-300] Loaded Airlines prefix: N={len(y)} D={X.shape[1]} C={C} steps={n_steps}", flush=True)

    clf, _ = build_tfm_classifier("tabiclv2", n_estimators=4)
    clf.fit(X[:256], y[:256])
    _ = clf.predict_proba(X[256:306])
    torch.cuda.synchronize()

    for pname in ["FIFO_2048", "MH_Bounded3_FS", "CatBoost_W1024"]:
        if pname in out["policies"]:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        reset_peak_vram()

        windows = [128, 512, 2048]
        agg = TheoreticalFixedShareAggregator(3, alpha=0.04, eta=1.0) if pname == "MH_Bounded3_FS" else None
        preds, yt_l, step_times = [], [], []
        rss_checkpoints = {}
        vram_checkpoints = {}

        for step in range(n_steps):
            s = 1000 + step * 250
            e = s + 250
            Xh, yh, Xc, yc = X[:s], y[:s], X[s:e], y[s:e]
            yt_l.append(yc)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if pname == "FIFO_2048":
                idx = select_fifo_indices(s, 2048)
                pr, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
            elif pname == "MH_Bounded3_FS":
                p_list, losses = [], []
                for w in windows:
                    idx = select_fifo_indices(s, w)
                    pk, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, C, sync_cuda=False)
                    p_list.append(pk)
                    losses.append(batch_nll(yc, pk, C))
                pr = agg.predict_proba(p_list)
                agg.update(np.asarray(losses))
            elif pname == "CatBoost_W1024":
                idx = select_fifo_indices(s, 1024)
                pr, _ = timed_catboost_predict_proba(Xh[idx], yh[idx], Xc, C, seed=42)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            step_times.append(dt)
            preds.append(pr)

            b_idx = step + 1
            if b_idx in (1, 50, 100, 150, 200, 250, 300):
                rss_checkpoints[f"b{b_idx}"] = round(_get_rss_mb(), 1)
                vram_checkpoints[f"b{b_idx}"] = round(get_peak_vram_mb() / 1024.0, 3)
                print(
                    f"    [STRESS-300 | {pname:14s}] batch {b_idx:3d}/300 | cum={sum(step_times):5.1f}s "
                    f"p50={np.median(step_times)*1000:5.1f}ms rss={rss_checkpoints[f'b{b_idx}']:.0f}MiB vram={vram_checkpoints[f'b{b_idx}']:.2f}GiB",
                    flush=True,
                )

        arr = np.asarray(step_times) * 1000.0
        m = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
        out["policies"][pname] = {
            "metrics": m,
            "latency_ms": {
                "mean": float(np.mean(arr)),
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "max": float(np.max(arr)),
                "total_s": float(np.sum(step_times)),
                "throughput_rows_per_s": float((n_steps * 250) / np.sum(step_times)),
            },
            "peak_vram_gib": float(get_peak_vram_mb() / 1024.0),
            "rss_mib_checkpoints": rss_checkpoints,
            "vram_gib_checkpoints": vram_checkpoints,
        }
        print(
            f"  [STRESS-300 DONE] {pname:14s} | Acc={m['acc']:.4f} NLL={m['nll']:.4f} | "
            f"p50={np.percentile(arr,50):.0f}ms p95={np.percentile(arr,95):.0f}ms p99={np.percentile(arr,99):.0f}ms | "
            f"RSS b1->b300: {rss_checkpoints['b1']}->{rss_checkpoints['b300']} MiB",
            flush=True,
        )
        _atomic_save(out_path, out)

    del clf
    gc.collect()
    torch.cuda.empty_cache()
    print("=== EXP I PART 4 COMPLETE ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "env_prof", "diffkv_grid", "srp_cat", "stress300"], default="all")
    args = ap.parse_args()
    if args.part in ("all", "env_prof"):
        run_env_prof()
    if args.part in ("all", "diffkv_grid"):
        run_diffkv_grid()
    if args.part in ("all", "srp_cat"):
        run_srp_cat()
    if args.part in ("all", "stress300"):
        run_stress300()


if __name__ == "__main__":
    main()
