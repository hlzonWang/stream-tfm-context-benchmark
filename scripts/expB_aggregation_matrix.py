#!/usr/bin/env python3
"""
Experiment B: Controlled Meta-Aggregation, Context-Bank Size, Regime-Memory,
Dynamic Regret, and Ensemble-Diversity Matrix on IDENTICAL Exp A Expert Forecasts.

Zero GPU required (~5 seconds on CPU inside Colab VM!).
Directly resolves Codex Audit §5.3, §5.4, F9, §6, and §8 P1 #3:
  - Evaluates 25+ aggregation policies & context banks on the EXACT SAME saved
    per-batch expert predictions (`expA/<stream>_experts.npz`).
  - Explicitly compares:
      * Bank sizes & O(1) bounded banks: Bounded2, Bounded3, Bounded4, Bank6
      * Theoretical Fixed-Share (eta=1, raw unclipped NLL) vs Hedge (alpha=0) vs
        Discounted Hedge vs AdaFixedShare heuristic (with eta clamping diagnostics!)
        vs Equal averaging vs LogPool vs RollingVal single-window selection
      * Matched-budget 7th expert inside ensemble: ConceptProbe vs CovOnly vs RandomPast
      * Cumulative dynamic regret (static S=0 and DP optimal S=1,2,4 switches)
      * Pairwise predictive disagreement, error correlation & Jensen NLL diversity bonus
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import (
    batch_nll,
    compute_dynamic_regret_stats,
    compute_ensemble_diversity,
    evaluate_classification,
)
from policies import (
    AdaFixedShareHeuristic,
    DiscountedHedgeAggregator,
    RollingValSelector,
    TheoreticalFixedShareAggregator,
    UniformAggregator,
)

RES_ROOT = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results")))
EXPA_DIR = RES_ROOT / "expA"
OUT_PATH = RES_ROOT / "expB" / "expB_aggregation_matrix.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

BANK6_KEYS = ["W128", "W256", "W512", "W1024", "W2048", "FullGrowing"]


def replay_aggregator(
    expert_tensors: List[np.ndarray],
    y_true: np.ndarray,
    batch_size: int,
    n_classes: int,
    agg,
) -> Dict:
    """
    Replay a meta-aggregator step-by-step on saved expert predictions.
    expert_tensors: list of K arrays, each shape (n_steps, batch_size, C).
    """
    K = len(expert_tensors)
    n_steps = expert_tensors[0].shape[0]
    preds_all = []
    agg_nlls = []
    exp_nlls = np.zeros((n_steps, K), dtype=np.float64)
    weight_hist = []

    for step in range(n_steps):
        yc = y_true[step * batch_size : (step + 1) * batch_size]
        step_p = [expert_tensors[k][step].astype(np.float64) for k in range(K)]
        weight_hist.append(agg.get_weights().tolist())
        p_mix = agg.predict_proba(step_p)
        preds_all.append(p_mix)
        agg_nlls.append(batch_nll(yc, p_mix, n_classes))
        for k in range(K):
            exp_nlls[step, k] = batch_nll(yc, step_p[k], n_classes)
        agg.update(exp_nlls[step])

    m = evaluate_classification(y_true, np.vstack(preds_all), n_classes)
    regret = compute_dynamic_regret_stats(np.asarray(agg_nlls), exp_nlls)
    out = {
        "metrics": m,
        "regret": regret,
        "final_weights": agg.get_weights().tolist(),
        "mean_weights": np.mean(np.asarray(weight_hist), axis=0).tolist(),
    }
    if isinstance(agg, AdaFixedShareHeuristic):
        etas = np.asarray(agg.eta_history, dtype=np.float64)
        out["ada_diag"] = {
            "mean_eta": float(np.mean(etas)),
            "min_eta": float(np.min(etas)),
            "max_eta": float(np.max(etas)),
            "frac_at_eta_max": float(np.mean(etas >= agg.eta_max - 1e-6)),
            "frac_at_eta_min": float(np.mean(etas <= agg.eta_min + 1e-6)),
        }
    return out


def analyze_stream(npz_path: Path, meta: Dict) -> Dict:
    data = np.load(npz_path)
    y_true = data["y_true"].astype(np.int64)
    n_steps = int(data["n_steps"])
    B = int(data["batch_size"])
    C = int(data["n_classes"])

    exps = {k: data[f"exp_{k}"] for k in [
        "W128", "W256", "W512", "W1024", "W2048", "FullGrowing",
        "RegMem_Concept", "RegMem_CovOnly", "RegMem_Random",
    ]}

    bank6 = [exps[k] for k in BANK6_KEYS]
    b2 = [exps["W256"], exps["W2048"]]
    b3 = [exps["W128"], exps["W512"], exps["W2048"]]
    b4 = [exps["W128"], exps["W256"], exps["W1024"], exps["W2048"]]
    b7_con = bank6 + [exps["RegMem_Concept"]]
    b7_cov = bank6 + [exps["RegMem_CovOnly"]]
    b7_rnd = bank6 + [exps["RegMem_Random"]]

    configs = [
        # --- Bounded O(1) multi-horizon banks ---
        ("Bounded2_Equal", b2, UniformAggregator(2)),
        ("Bounded2_FS_Theory", b2, TheoreticalFixedShareAggregator(2, alpha=0.04, eta=1.0)),
        ("Bounded3_Equal", b3, UniformAggregator(3)),
        ("Bounded3_FS_Theory", b3, TheoreticalFixedShareAggregator(3, alpha=0.04, eta=1.0)),
        ("Bounded4_Equal", b4, UniformAggregator(4)),
        ("Bounded4_FS_Theory", b4, TheoreticalFixedShareAggregator(4, alpha=0.04, eta=1.0)),
        # --- Full 6-scale bank: Complete Online Aggregation Matrix ---
        ("Bank6_Equal", bank6, UniformAggregator(6)),
        ("Bank6_Hedge_eta1", bank6, TheoreticalFixedShareAggregator(6, alpha=0.0, eta=1.0)),
        ("Bank6_FS_Theory_a001", bank6, TheoreticalFixedShareAggregator(6, alpha=0.01, eta=1.0)),
        ("Bank6_FS_Theory_a004", bank6, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=1.0)),
        ("Bank6_FS_Theory_a010", bank6, TheoreticalFixedShareAggregator(6, alpha=0.10, eta=1.0)),
        ("Bank6_FS_Theory_a015", bank6, TheoreticalFixedShareAggregator(6, alpha=0.15, eta=1.0)),
        ("Bank6_FS_eta05", bank6, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=0.5)),
        ("Bank6_FS_eta20", bank6, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=2.0)),
        ("Bank6_FS_eta40", bank6, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=4.0)),
        ("Bank6_DiscHedge_g085", bank6, DiscountedHedgeAggregator(6, gamma=0.85, eta=1.0)),
        ("Bank6_DiscHedge_g090", bank6, DiscountedHedgeAggregator(6, gamma=0.90, eta=1.0)),
        ("Bank6_DiscHedge_g095", bank6, DiscountedHedgeAggregator(6, gamma=0.95, eta=1.0)),
        ("Bank6_AdaFS_Heuristic", bank6, AdaFixedShareHeuristic(6, alpha=0.04)),
        ("Bank6_LogPool_FS", bank6, TheoreticalFixedShareAggregator(6, alpha=0.04, eta=1.0, log_pool=True)),
        ("Bank6_RollingVal_Select", bank6, RollingValSelector(6, gamma=0.70, default_idx=5)),
        # --- Matched-budget 7th expert inside ensemble (Fixes Codex F9) ---
        ("Bank7_Concept_Equal", b7_con, UniformAggregator(7)),
        ("Bank7_Concept_FS_Theory", b7_con, TheoreticalFixedShareAggregator(7, alpha=0.04, eta=1.0)),
        ("Bank7_Concept_AdaFS", b7_con, AdaFixedShareHeuristic(7, alpha=0.04)),
        ("Bank7_CovOnly_Equal", b7_cov, UniformAggregator(7)),
        ("Bank7_CovOnly_FS_Theory", b7_cov, TheoreticalFixedShareAggregator(7, alpha=0.04, eta=1.0)),
        ("Bank7_CovOnly_AdaFS", b7_cov, AdaFixedShareHeuristic(7, alpha=0.04)),
        ("Bank7_Random_Equal", b7_rnd, UniformAggregator(7)),
        ("Bank7_Random_FS_Theory", b7_rnd, TheoreticalFixedShareAggregator(7, alpha=0.04, eta=1.0)),
        ("Bank7_Random_AdaFS", b7_rnd, AdaFixedShareHeuristic(7, alpha=0.04)),
    ]

    results = {}
    for cname, tensors, agg in configs:
        results[cname] = replay_aggregator(tensors, y_true, B, C, agg)

    # Hindsight Oracles (Static best single horizon & Dynamic step-wise best horizon)
    per_exp_nll = np.zeros((n_steps, 6), dtype=np.float64)
    for k in range(6):
        for s in range(n_steps):
            yc = y_true[s * B : (s + 1) * B]
            per_exp_nll[s, k] = batch_nll(yc, bank6[k][s], C)
    best_static_k = int(np.argmin(np.sum(per_exp_nll, axis=0)))
    oracle_static_p = np.vstack([bank6[best_static_k][s] for s in range(n_steps)])
    oracle_dyn_p = np.vstack([bank6[int(np.argmin(per_exp_nll[s]))][s] for s in range(n_steps)])
    results["Bank6_Oracle_Static"] = {
        "metrics": evaluate_classification(y_true, oracle_static_p, C),
        "best_static_expert": BANK6_KEYS[best_static_k],
    }
    results["Bank6_Oracle_Dynamic"] = {
        "metrics": evaluate_classification(y_true, oracle_dyn_p, C),
    }

    # Ensemble Diversity & Error-Correlation Decomposition across the 6 horizons
    flat_bank6 = [np.vstack([bank6[k][s] for s in range(n_steps)]) for k in range(6)]
    flat_b3 = [np.vstack([b3[k][s] for s in range(n_steps)]) for k in range(3)]
    diversity = {
        "bank6": compute_ensemble_diversity(flat_bank6, y_true),
        "bounded3": compute_ensemble_diversity(flat_b3, y_true),
    }

    return {
        "name": meta["name"],
        "group": meta["group"],
        "family": meta["family"],
        "is_iid": meta["is_iid"],
        "n_steps": n_steps,
        "diversity": diversity,
        "aggregators": results,
    }


def main():
    t0 = time.perf_counter()
    merged_meta = json.loads((EXPA_DIR / "expA_all_22_streams.json").read_text())
    meta_by_name = {m["name"]: m for m in merged_meta}

    expected_22 = {
        "Airlines", "Bank_Marketing", "ClickPred_KDD12", "Covertype",
        "EEG_Eye_State", "Electricity", "Elevators_IID", "GasSensor_Drift",
        "GesturePhase", "House16H_IID", "Insects_abrupt", "Insects_abrupt_imb",
        "Insects_gradual", "Insects_incremental", "Insects_incremental_abrupt",
        "Insects_incremental_reoccurring", "Magic_IID", "NOAA_Weather",
        "Nomao", "Phishing", "Phoneme_IID", "Rialto",
    }
    if set(meta_by_name.keys()) != expected_22:
        raise ValueError(
            f"expA_all_22_streams.json stream manifest mismatch: "
            f"missing={sorted(expected_22 - set(meta_by_name.keys()))}"
        )

    stream_rows = []
    missing_npz = []
    for name, meta in meta_by_name.items():
        fp = meta.get("fingerprint")
        cand = [EXPA_DIR / f"{name}_{fp}_experts.npz"] if fp else []
        cand.append(EXPA_DIR / f"{name}_experts.npz")
        npz = next((p for p in cand if p.exists()), cand[0])
        if not npz.exists():
            missing_npz.append(str(npz))
            continue
        row = analyze_stream(npz, meta)
        stream_rows.append(row)
    if missing_npz:
        raise FileNotFoundError(
            f"Missing {len(missing_npz)} required *_experts.npz file(s) (first: {missing_npz[0]}). "
            "Run scripts/expA_unified_benchmark.py first, or run scripts/export_expB_from_expA.py "
            "to export expB from shipped inline JSON replay logs."
        )

    # Aggregate summaries by group: non_insects_drifting (12), insects_taxonomy (6), all_drifting (18),
    # family_weighted_13 (12 non-Insects + 1 mean of 6 Insects), stationary_iid (4)
    def summarize_group(rows: List[Dict]) -> Dict:
        if not rows:
            return {}
        keys = list(rows[0]["aggregators"].keys())
        out = {}
        for k in keys:
            out[k] = {
                mk: float(np.mean([r["aggregators"][k]["metrics"][mk] for r in rows]))
                for mk in ["acc", "f1", "nll", "brier", "ece"]
            }
            if "regret" in rows[0]["aggregators"][k]:
                out[k]["mean_static_regret"] = float(np.mean([r["aggregators"][k]["regret"]["static_regret"] for r in rows]))
                out[k]["mean_dyn_regret_S2"] = float(np.mean([r["aggregators"][k]["regret"]["dynamic_regret_S2"] for r in rows]))
        return out

    non_ins = [r for r in stream_rows if r["group"] == "non_insects_drifting"]
    ins = [r for r in stream_rows if r["group"] == "insects_taxonomy"]
    all_dr = non_ins + ins
    iid = [r for r in stream_rows if r["group"] == "stationary_iid"]

    # Family-equal-weighted summary (each of 12 non-Insects has weight 1/13, Insects family mean has weight 1/13)
    fam_summary = {}
    if non_ins and ins:
        s_ni = summarize_group(non_ins)
        s_in = summarize_group(ins)
        for k in s_ni:
            fam_summary[k] = {}
            for mk in s_ni[k]:
                fam_summary[k][mk] = float((len(non_ins) * s_ni[k][mk] + 1.0 * s_in[k][mk]) / (len(non_ins) + 1.0))

    payload = {
        "wall_time_s": float(time.perf_counter() - t0),
        "n_streams": len(stream_rows),
        "summary_non_insects_12": summarize_group(non_ins),
        "summary_insects_6": summarize_group(ins),
        "summary_all_drifting_18": summarize_group(all_dr),
        "summary_family_weighted_13": fam_summary,
        "summary_iid_4": summarize_group(iid),
        "streams": stream_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"=== EXP B COMPLETE ({len(stream_rows)} streams in {payload['wall_time_s']:.2f}s) ===", flush=True)
    for grp_name, s in [
        ("NON-INSECTS (12)", payload["summary_non_insects_12"]),
        ("INSECTS (6)", payload["summary_insects_6"]),
        ("FAMILY-WEIGHTED (13)", payload["summary_family_weighted_13"]),
        ("IID CONTROLS (4)", payload["summary_iid_4"]),
    ]:
        print(f"\n--- {grp_name} ---", flush=True)
        for m in [
            "Bounded3_Equal", "Bounded3_FS_Theory", "Bounded4_FS_Theory",
            "Bank6_Equal", "Bank6_Hedge_eta1", "Bank6_FS_Theory_a004", "Bank6_DiscHedge_g090",
            "Bank6_AdaFS_Heuristic", "Bank6_LogPool_FS", "Bank6_RollingVal_Select",
            "Bank7_Concept_FS_Theory", "Bank7_CovOnly_FS_Theory", "Bank7_Random_FS_Theory",
            "Bank6_Oracle_Static", "Bank6_Oracle_Dynamic",
        ]:
            if m in s:
                v = s[m]
                print(f"  {m:26s} | Acc={v['acc']:.4f} F1={v['f1']:.4f} NLL={v['nll']:.4f} ECE={v['ece']:.4f}", flush=True)


if __name__ == "__main__":
    main()
