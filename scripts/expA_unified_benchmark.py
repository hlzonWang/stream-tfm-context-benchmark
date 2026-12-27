#!/usr/bin/env python3
"""
Experiment A: Unified Strictly-Causal 22-Stream Benchmark on TabICLv2 + Non-TFM Baselines.

Runs EVERY stream in the 22-stream classification suite (12 non-Insects real-world +
6 Insects drift-taxonomy + 4 stationary IID controls) under ONE exact, fingerprinted,
strictly causal protocol (warmup=1000, B=250, max_n=7000 -> 24 batches, Phoneme=17 batches):

  1. Saves per-batch probability predictions (.npz float32) AND exact CUDA-synchronized
     timings for all 9 TFM context experts:
       [W128, W256, W512, W1024, W2048, FullGrowing,
        RegimeMem_Concept, RegimeMem_CovOnly, RegimeMem_Random]
     enabling Exp B to evaluate 25+ online aggregators on IDENTICAL expert forecasts!
  2. Evaluates ALL competing single-buffer TFM context policies:
       Frozen, MC_Bag (6-call matched calls, exact avg rows logged),
       ExpDecay_250, ExpDecay_1000, DualFIFO (1024),
       CURE_Dedup (1024, 0 duplicates asserted!), ADWIN_Sym, ADWIN_DegradeOnly
  3. Evaluates strong non-TFM streaming & multi-horizon GBDT baselines:
       River_ARF, LGBM_Full, LGBM_W1024, MH_LGBM_Equal, MH_LGBM_FS,
       CatBoost_Full, CatBoost_W1024, MH_CatBoost_Equal, MH_CatBoost_FS

Supports `--streams s1,s2,...` for crash-proof chunked execution with config-fingerprinted caching.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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

from metrics import (
    batch_nll,
    compute_dynamic_regret_stats,
    compute_ensemble_diversity,
    evaluate_classification,
    summarize_latency_stats,
)
from models import (
    RiverARFBaseline,
    build_tfm_classifier,
    timed_catboost_predict_proba,
    timed_lgbm_predict_proba,
    timed_tfm_predict_proba,
)
from policies import (
    ADWINResetPolicy,
    AdaFixedShareHeuristic,
    CUREPolicy,
    DiscountedHedgeAggregator,
    RollingValSelector,
    TheoreticalFixedShareAggregator,
    UniformAggregator,
    select_dualfifo_indices,
    select_expdecay_indices,
    select_fifo_indices,
    select_regime_memory_indices,
)
from streams import load_classification_suite

warnings.filterwarnings("ignore")

PROTOCOL_VERSION = "pvldb_eab_v1_strict_causal_7000"
OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expA"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_fingerprint(cfg: Dict) -> str:
    raw = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def run_single_stream(
    stream: Dict,
    tfm_clf,
    tfm_prov: Dict,
    warmup: int = 1000,
    batch_size: int = 250,
    max_steps: int = 24,
    seed: int = 42,
    fp: str = "",
) -> Dict:
    t_stream0 = time.perf_counter()
    name = stream["name"]
    X, y, C = stream["X"], stream["y"], stream["n_classes"]
    n_steps = min(max_steps, (len(y) - warmup) // batch_size)
    rng = np.random.RandomState(seed)

    # 9 base TFM experts whose per-batch predictions we save verbatim for Exp B
    expert_names = [
        "W128", "W256", "W512", "W1024", "W2048", "FullGrowing",
        "RegMem_Concept", "RegMem_CovOnly", "RegMem_Random",
    ]
    expert_windows = [128, 256, 512, 1024, 2048, None]
    exp_probs: Dict[str, List[np.ndarray]] = {k: [] for k in expert_names}
    exp_times: Dict[str, List[float]] = {k: [] for k in expert_names}
    exp_fit_times: Dict[str, List[float]] = {k: [] for k in expert_names}
    exp_pred_times: Dict[str, List[float]] = {k: [] for k in expert_names}
    exp_rows: Dict[str, List[int]] = {k: [] for k in expert_names}
    exp_cpu_sel_times: Dict[str, List[float]] = {k: [] for k in ["RegMem_Concept", "RegMem_CovOnly", "RegMem_Random"]}
    regmem_fallbacks = 0

    # Competing single-buffer TFM policies
    single_names = [
        "Frozen", "MC_Bag", "ExpDecay_250", "ExpDecay_1000",
        "DualFIFO", "CURE_Dedup", "ADWIN_Sym", "ADWIN_DegradeOnly",
    ]
    single_probs: Dict[str, List[np.ndarray]] = {k: [] for k in single_names}
    single_times: Dict[str, List[float]] = {k: [] for k in single_names}
    single_rows: Dict[str, List[int]] = {k: [] for k in single_names}

    # Initialize stateful policies on warmup
    cure = CUREPolicy(budget=1024, recent_keep=256, legacy_allow_dups=False)
    cure.init_warmup(X[:warmup], y[:warmup])
    adwin_sym = ADWINResetPolicy(delta=0.002, reset_keep=256, degrade_only=False)
    adwin_deg = ADWINResetPolicy(delta=0.002, reset_keep=256, degrade_only=True)

    # Non-TFM baselines (River ARF + LightGBM + CatBoost including 6-scale Multi-Horizon!)
    arf = RiverARFBaseline(n_classes=C, n_models=10, seed=seed)
    arf_warmup_s = arf.warmup_fit(X[:warmup], y[:warmup])
    non_tfm_names = [
        "River_ARF",
        "LGBM_Full", "LGBM_W1024", "MH_LGBM_Equal", "MH_LGBM_FS",
        "CatBoost_Full", "CatBoost_W1024", "MH_CatBoost_Equal", "MH_CatBoost_FS",
    ]
    non_tfm_probs: Dict[str, List[np.ndarray]] = {k: [] for k in non_tfm_names}
    non_tfm_times: Dict[str, List[float]] = {k: [] for k in non_tfm_names}
    lgbm_fs = TheoreticalFixedShareAggregator(n_experts=6, alpha=0.04, eta=1.0)
    cb_fs = TheoreticalFixedShareAggregator(n_experts=6, alpha=0.04, eta=1.0)
    lgbm_eq = UniformAggregator(n_experts=6)
    cb_eq = UniformAggregator(n_experts=6)

    y_batches: List[np.ndarray] = []

    for step in range(n_steps):
        s = warmup + step * batch_size
        e = s + batch_size
        Xh, yh = X[:s], y[:s]
        Xc, yc = X[s:e], y[s:e]
        y_batches.append(yc)

        # --- 1. Six geometric + full TFM horizons ---
        for ename, w in zip(expert_names[:6], expert_windows):
            idx = select_fifo_indices(s, w)
            pr, td = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, backbone="tabiclv2")
            exp_probs[ename].append(pr)
            exp_times[ename].append(td["total_s"])
            exp_fit_times[ename].append(td["fit_s"])
            exp_pred_times[ename].append(td["predict_s"])
            exp_rows[ename].append(int(len(idx)))

        # --- 2. Three strictly matched-budget (1000 rows) Regime Memory experts ---
        rec_X, rec_y = Xh[-batch_size:], yh[-batch_size:]
        for ename, rmode in [
            ("RegMem_Concept", "concept_probe"),
            ("RegMem_CovOnly", "cov_only"),
            ("RegMem_Random", "random_past"),
        ]:
            ts0 = time.perf_counter()
            idx_m, rdiag = select_regime_memory_indices(
                Xh, yh, Xc, rec_X, rec_y,
                mode=rmode, task="classification",
                chunk_size=batch_size, n_past_chunks=3,
                lambda_cov=0.10, max_candidates=30,
                use_cur_covariates=True,
                rng=np.random.RandomState(seed + 1000 + step),
            )
            sel_s = float(time.perf_counter() - ts0)
            if rmode == "concept_probe":
                regmem_fallbacks += int(rdiag["fallback_single_class"])
            pr, td = timed_tfm_predict_proba(tfm_clf, Xh[idx_m], yh[idx_m], Xc, C, backbone="tabiclv2")
            exp_probs[ename].append(pr)
            exp_cpu_sel_times[ename].append(sel_s)
            exp_times[ename].append(sel_s + td["total_s"])
            exp_fit_times[ename].append(td["fit_s"])
            exp_pred_times[ename].append(td["predict_s"])
            exp_rows[ename].append(int(len(idx_m)))

        # --- 3. Competing single-buffer TFM policies ---
        # Frozen (warmup only)
        pr_fr, td_fr = timed_tfm_predict_proba(tfm_clf, X[:warmup], y[:warmup], Xc, C, backbone="tabiclv2")
        single_probs["Frozen"].append(pr_fr)
        single_times["Frozen"].append(td_fr["total_s"])
        single_rows["Frozen"].append(warmup)

        # MC_Bag (6 uniform random bags of size min(s, 1500) matching the 6-scale bank call count)
        mc_p_list, mc_t, mc_r = [], 0.0, 0
        for b in range(6):
            bag_sz = min(s, 1500)
            bidx = np.sort(rng.choice(s, size=bag_sz, replace=False))
            pb, tdb = timed_tfm_predict_proba(tfm_clf, Xh[bidx], yh[bidx], Xc, C, backbone="tabiclv2")
            mc_p_list.append(pb)
            mc_t += tdb["total_s"]
            mc_r += bag_sz
        single_probs["MC_Bag"].append(np.mean(mc_p_list, axis=0))
        single_times["MC_Bag"].append(mc_t)
        single_rows["MC_Bag"].append(mc_r)

        # ExpDecay-250 & ExpDecay-1000 (budget=1024)
        for ename, hl in [("ExpDecay_250", 250.0), ("ExpDecay_1000", 1000.0)]:
            ts0 = time.perf_counter()
            eidx = select_expdecay_indices(s, budget=1024, half_life=hl, rng=np.random.RandomState(seed + 2000 + step))
            sel_s = float(time.perf_counter() - ts0)
            pe, tde = timed_tfm_predict_proba(tfm_clf, Xh[eidx], yh[eidx], Xc, C, backbone="tabiclv2")
            single_probs[ename].append(pe)
            single_times[ename].append(sel_s + tde["total_s"])
            single_rows[ename].append(int(len(eidx)))

        # DualFIFO (budget=1024)
        ts0 = time.perf_counter()
        df_idx = select_dualfifo_indices(yh, budget=1024, short_frac=0.5)
        sel_s = float(time.perf_counter() - ts0)
        p_df, td_df = timed_tfm_predict_proba(tfm_clf, Xh[df_idx], yh[df_idx], Xc, C, backbone="tabiclv2")
        single_probs["DualFIFO"].append(p_df)
        single_times["DualFIFO"].append(sel_s + td_df["total_s"])
        single_rows["DualFIFO"].append(int(len(df_idx)))

        # CURE_Dedup (budget=1024, 0 duplicate rows verified!)
        ts0 = time.perf_counter()
        c_idx = cure.get_context_indices(s)
        sel_s = float(time.perf_counter() - ts0)
        p_cure, td_cure = timed_tfm_predict_proba(tfm_clf, Xh[c_idx], yh[c_idx], Xc, C, backbone="tabiclv2")
        ts1 = time.perf_counter()
        cure.update(X[:e], y[:e], s, e, p_cure)
        upd_s = float(time.perf_counter() - ts1)
        single_probs["CURE_Dedup"].append(p_cure)
        single_times["CURE_Dedup"].append(sel_s + td_cure["total_s"] + upd_s)
        single_rows["CURE_Dedup"].append(int(len(c_idx)))

        # ADWIN_Sym & ADWIN_DegradeOnly
        for ename, pol in [("ADWIN_Sym", adwin_sym), ("ADWIN_DegradeOnly", adwin_deg)]:
            ts0 = time.perf_counter()
            aidx = pol.get_context_indices(s)
            sel_s = float(time.perf_counter() - ts0)
            pa, tda = timed_tfm_predict_proba(tfm_clf, Xh[aidx], yh[aidx], Xc, C, backbone="tabiclv2")
            ts1 = time.perf_counter()
            pol.update(yc, pa, e)
            upd_s = float(time.perf_counter() - ts1)
            single_probs[ename].append(pa)
            single_times[ename].append(sel_s + tda["total_s"] + upd_s)
            single_rows[ename].append(int(len(aidx)))

        # --- 4. Non-TFM baselines (River ARF + LightGBM 6-scale + CatBoost 6-scale) ---
        p_arf, td_arf = arf.predict_and_update(Xc, yc)
        non_tfm_probs["River_ARF"].append(p_arf)
        non_tfm_times["River_ARF"].append(td_arf["total_s"])

        # LightGBM 6-scale bank
        lg_list, lg_losses, lg_tot_t = [], [], 0.0
        for wi, w in enumerate(expert_windows):
            idx = select_fifo_indices(s, w)
            plg, tdlg = timed_lgbm_predict_proba(Xh[idx], yh[idx], Xc, C, seed=seed)
            lg_list.append(plg)
            lg_losses.append(batch_nll(yc, plg, C))
            lg_tot_t += tdlg["total_s"]
            if w == 1024:
                non_tfm_probs["LGBM_W1024"].append(plg)
                non_tfm_times["LGBM_W1024"].append(tdlg["total_s"])
            elif w is None:
                non_tfm_probs["LGBM_Full"].append(plg)
                non_tfm_times["LGBM_Full"].append(tdlg["total_s"])
        non_tfm_probs["MH_LGBM_Equal"].append(lgbm_eq.predict_proba(lg_list))
        non_tfm_times["MH_LGBM_Equal"].append(lg_tot_t)
        non_tfm_probs["MH_LGBM_FS"].append(lgbm_fs.predict_proba(lg_list))
        non_tfm_times["MH_LGBM_FS"].append(lg_tot_t)
        lgbm_fs.update(np.asarray(lg_losses))

        # CatBoost 6-scale bank
        cb_list, cb_losses, cb_tot_t = [], [], 0.0
        for wi, w in enumerate(expert_windows):
            idx = select_fifo_indices(s, w)
            pcb, tdcb = timed_catboost_predict_proba(Xh[idx], yh[idx], Xc, C, seed=seed)
            cb_list.append(pcb)
            cb_losses.append(batch_nll(yc, pcb, C))
            cb_tot_t += tdcb["total_s"]
            if w == 1024:
                non_tfm_probs["CatBoost_W1024"].append(pcb)
                non_tfm_times["CatBoost_W1024"].append(tdcb["total_s"])
            elif w is None:
                non_tfm_probs["CatBoost_Full"].append(pcb)
                non_tfm_times["CatBoost_Full"].append(tdcb["total_s"])
        non_tfm_probs["MH_CatBoost_Equal"].append(cb_eq.predict_proba(cb_list))
        non_tfm_times["MH_CatBoost_Equal"].append(cb_tot_t)
        non_tfm_probs["MH_CatBoost_FS"].append(cb_fs.predict_proba(cb_list))
        non_tfm_times["MH_CatBoost_FS"].append(cb_tot_t)
        cb_fs.update(np.asarray(cb_losses))

        if (step + 1) % 6 == 0 or (step + 1) == n_steps:
            elapsed = time.perf_counter() - t_stream0
            print(f"    [{name}] step {step+1:2d}/{n_steps} done ({elapsed:.1f}s elapsed)", flush=True)

    # --- Save compressed per-batch expert probabilities (.npz, float64 for exact Exp B CPU replay) ---
    yt_all = np.concatenate(y_batches)
    npz_payload = {"y_true": yt_all.astype(np.int64), "n_steps": np.array(n_steps), "batch_size": np.array(batch_size), "n_classes": np.array(C)}
    for k in expert_names:
        # shape: (n_steps, batch_size, C)
        npz_payload[f"exp_{k}"] = np.stack(exp_probs[k], axis=0).astype(np.float64)
    npz_path = OUT_DIR / f"{name}_{fp}_experts.npz" if fp else OUT_DIR / f"{name}_experts.npz"
    np.savez_compressed(npz_path, **npz_payload)

    # --- Evaluate all methods with exact unrounded metrics ---
    metrics = {}
    latency = {}
    avg_ctx_rows = {}
    for k in expert_names:
        metrics[k] = evaluate_classification(yt_all, np.vstack(exp_probs[k]), C)
        latency[k] = summarize_latency_stats(exp_times[k], batch_size)
        latency[k]["mean_fit_ms"] = float(np.mean(exp_fit_times[k]) * 1000.0)
        latency[k]["mean_pred_ms"] = float(np.mean(exp_pred_times[k]) * 1000.0)
        if k in exp_cpu_sel_times:
            latency[k]["mean_cpu_sel_ms"] = float(np.mean(exp_cpu_sel_times[k]) * 1000.0)
        avg_ctx_rows[k] = float(np.mean(exp_rows[k]))
    for k in single_names:
        metrics[k] = evaluate_classification(yt_all, np.vstack(single_probs[k]), C)
        latency[k] = summarize_latency_stats(single_times[k], batch_size)
        avg_ctx_rows[k] = float(np.mean(single_rows[k]))
    for k in non_tfm_names:
        metrics[k] = evaluate_classification(yt_all, np.vstack(non_tfm_probs[k]), C)
        latency[k] = summarize_latency_stats(non_tfm_times[k], batch_size)

    # Complete 30-aggregator controlled replay on IDENTICAL expert predictions (inline Exp B!)
    def _replay(keys: List[str], agg):
        K = len(keys)
        preds_a, agg_nlls = [], []
        e_nlls = np.zeros((n_steps, K), dtype=np.float64)
        w_hist = []
        for step in range(n_steps):
            sp = [exp_probs[k][step].astype(np.float64) for k in keys]
            w_hist.append(agg.get_weights().tolist())
            pm = agg.predict_proba(sp)
            preds_a.append(pm)
            agg_nlls.append(batch_nll(y_batches[step], pm, C))
            for k in range(K):
                e_nlls[step, k] = batch_nll(y_batches[step], sp[k], C)
            agg.update(e_nlls[step])
        out_r = {
            "metrics": evaluate_classification(yt_all, np.vstack(preds_a), C),
            "regret": compute_dynamic_regret_stats(np.asarray(agg_nlls), e_nlls),
            "mean_weights": np.mean(np.asarray(w_hist), axis=0).tolist(),
        }
        if isinstance(agg, AdaFixedShareHeuristic):
            etas = np.asarray(agg.eta_history, dtype=np.float64)
            out_r["ada_diag"] = {
                "mean_eta": float(np.mean(etas)),
                "frac_at_eta_max": float(np.mean(etas >= agg.eta_max - 1e-6)),
            }
        return out_r

    b6_k = ["W128", "W256", "W512", "W1024", "W2048", "FullGrowing"]
    b2_k = ["W256", "W2048"]
    b3_k = ["W128", "W512", "W2048"]
    b4_k = ["W128", "W256", "W1024", "W2048"]
    replay_cfgs = [
        ("Bounded2_Equal", b2_k, UniformAggregator(2)),
        ("Bounded2_FS_Theory", b2_k, TheoreticalFixedShareAggregator(2, alpha=0.04, eta=1.0)),
        ("Bounded3_Equal", b3_k, UniformAggregator(3)),
        ("Bounded3_FS_Theory", b3_k, TheoreticalFixedShareAggregator(3, alpha=0.04, eta=1.0)),
        ("Bounded4_Equal", b4_k, UniformAggregator(4)),
        ("Bounded4_FS_Theory", b4_k, TheoreticalFixedShareAggregator(4, alpha=0.04, eta=1.0)),
        ("Bank6_Equal", b6_k, UniformAggregator(6)),
        ("Bank6_Hedge_eta1", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.0, eta=1.0)),
        ("Bank6_FS_Theory_a001", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.01, eta=1.0)),
        ("Bank6_FS_Theory_a004", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=1.0)),
        ("Bank6_FS_Theory_a010", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.10, eta=1.0)),
        ("Bank6_FS_Theory_a015", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.15, eta=1.0)),
        ("Bank6_FS_eta05", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=0.5)),
        ("Bank6_FS_eta20", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=2.0)),
        ("Bank6_FS_eta40", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=4.0)),
        ("Bank6_DiscHedge_g085", b6_k, DiscountedHedgeAggregator(6, gamma=0.85, eta=1.0)),
        ("Bank6_DiscHedge_g090", b6_k, DiscountedHedgeAggregator(6, gamma=0.90, eta=1.0)),
        ("Bank6_DiscHedge_g095", b6_k, DiscountedHedgeAggregator(6, gamma=0.95, eta=1.0)),
        ("Bank6_AdaFS_Heuristic", b6_k, AdaFixedShareHeuristic(6, alpha=0.04)),
        ("Bank6_LogPool_FS", b6_k, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=1.0, log_pool=True)),
        ("Bank6_RollingVal_Select", b6_k, RollingValSelector(6, gamma=0.70, default_idx=5)),
        ("Bank7_Concept_Equal", b6_k + ["RegMem_Concept"], UniformAggregator(7)),
        ("Bank7_Concept_FS_Theory", b6_k + ["RegMem_Concept"], TheoreticalFixedShareAggregator(7, alpha=0.04, eta=1.0)),
        ("Bank7_Concept_AdaFS", b6_k + ["RegMem_Concept"], AdaFixedShareHeuristic(7, alpha=0.04)),
        ("Bank7_CovOnly_Equal", b6_k + ["RegMem_CovOnly"], UniformAggregator(7)),
        ("Bank7_CovOnly_FS_Theory", b6_k + ["RegMem_CovOnly"], TheoreticalFixedShareAggregator(7, alpha=0.04, eta=1.0)),
        ("Bank7_CovOnly_AdaFS", b6_k + ["RegMem_CovOnly"], AdaFixedShareHeuristic(7, alpha=0.04)),
        ("Bank7_Random_Equal", b6_k + ["RegMem_Random"], UniformAggregator(7)),
        ("Bank7_Random_FS_Theory", b6_k + ["RegMem_Random"], TheoreticalFixedShareAggregator(7, alpha=0.04, eta=1.0)),
        ("Bank7_Random_AdaFS", b6_k + ["RegMem_Random"], AdaFixedShareHeuristic(7, alpha=0.04)),
    ]
    expB_replay = {}
    for cname, keys, agg_obj in replay_cfgs:
        expB_replay[cname] = _replay(keys, agg_obj)
        metrics[cname] = expB_replay[cname]["metrics"]
    metrics["MH6_Equal"] = metrics["Bank6_Equal"]
    metrics["MH6_FS_Theory"] = metrics["Bank6_FS_Theory_a004"]

    # Hindsight Static & Dynamic Oracles + Diversity Decomposition
    per_e_nll = np.array([[batch_nll(y_batches[st], exp_probs[k][st], C) for k in b6_k] for st in range(n_steps)])
    best_sk = int(np.argmin(np.sum(per_e_nll, axis=0)))
    expB_replay["Bank6_Oracle_Static"] = {
        "metrics": evaluate_classification(yt_all, np.vstack(exp_probs[b6_k[best_sk]]), C),
        "best_static_expert": b6_k[best_sk],
    }
    expB_replay["Bank6_Oracle_Dynamic"] = {
        "metrics": evaluate_classification(yt_all, np.vstack([exp_probs[b6_k[int(np.argmin(per_e_nll[st]))]][st] for st in range(n_steps)]), C),
    }
    diversity = {
        "bank6": compute_ensemble_diversity([np.vstack(exp_probs[k]) for k in b6_k], yt_all),
        "bounded3": compute_ensemble_diversity([np.vstack(exp_probs[k]) for k in b3_k], yt_all),
    }

    res = {
        "protocol_version": PROTOCOL_VERSION,
        "name": name,
        "source": stream["source"],
        "group": stream["group"],
        "family": stream["family"],
        "drift_type": stream["drift_type"],
        "cap_mode": stream["cap_mode"],
        "is_iid": stream["is_iid"],
        "n_raw": stream["n_raw"],
        "n_samples": stream["n_samples"],
        "n_features": stream["n_features"],
        "n_classes": C,
        "warmup": warmup,
        "batch_size": batch_size,
        "n_steps": n_steps,
        "n_test_rows": int(len(yt_all)),
        "preproc_diag": stream["preproc_diag"],
        "class_diag": stream["class_diag"],
        "tfm_provenance": tfm_prov,
        "diagnostics": {
            "cure_mean_unique_rows": float(np.mean(cure.unique_row_counts)),
            "cure_max_duplicates": int(max(cure.duplicate_counts)),
            "adwin_sym_resets": int(adwin_sym.n_resets),
            "adwin_deg_resets": int(adwin_deg.n_resets),
            "adwin_deg_suppressed": int(adwin_deg.n_suppressed_improvements),
            "regmem_concept_fallbacks": int(regmem_fallbacks),
            "arf_warmup_s": float(arf_warmup_s),
        },
        "avg_ctx_rows": avg_ctx_rows,
        "metrics": metrics,
        "expB_replay": expB_replay,
        "diversity": diversity,
        "latency": latency,
        "wall_time_s": float(time.perf_counter() - t_stream0),
    }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--streams", type=str, default="", help="Comma-separated stream names (default: all 22)")
    parser.add_argument("--force", action="store_true", help="Ignore existing fingerprinted cache")
    args = parser.parse_args()

    cfg = {
        "protocol_version": PROTOCOL_VERSION,
        "backbone": "tabiclv2",
        "n_estimators": 4,
        "warmup": 1000,
        "batch_size": 250,
        "max_steps": 24,
        "max_n": 7000,
        "seed": 42,
    }
    fp = make_fingerprint(cfg)
    subset = [s.strip() for s in args.streams.split(",") if s.strip()] or None

    print(f"=== EXP A UNIFIED CAUSAL BENCHMARK | fp={fp} | streams={subset or 'ALL_22'} ===", flush=True)
    clf, prov = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")
    streams = load_classification_suite(max_n=7000, warmup=1000, subset=subset)

    for st in streams:
        out_json = OUT_DIR / f"{st['name']}_{fp}.json"
        out_npz = OUT_DIR / f"{st['name']}_{fp}_experts.npz"
        if out_json.exists() and out_npz.exists() and not args.force:
            print(f"  [CACHED] {st['name']} ({out_json.name})", flush=True)
            continue
        r = run_single_stream(st, clf, prov, warmup=1000, batch_size=250, max_steps=24, seed=42, fp=fp)
        r["config"] = cfg
        r["fingerprint"] = fp
        out_json.write_text(json.dumps(r, indent=2))
        m = r["metrics"]
        d = r["diagnostics"]
        print(
            f"  [DONE] {st['name']:26s} | Full={m['FullGrowing']['acc']:.4f} W128={m['W128']['acc']:.4f} "
            f"DualF={m['DualFIFO']['acc']:.4f} CURE={m['CURE_Dedup']['acc']:.4f}(dup={d['cure_max_duplicates']}) "
            f"ADW-D={m['ADWIN_DegradeOnly']['acc']:.4f}(r={d['adwin_deg_resets']}) | "
            f"MH6-Eq={m['MH6_Equal']['acc']:.4f} MH6-FS={m['MH6_FS_Theory']['acc']:.4f} "
            f"CB-MH={m['MH_CatBoost_FS']['acc']:.4f} [{r['wall_time_s']:.1f}s]",
            flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
