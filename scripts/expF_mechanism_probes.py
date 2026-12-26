#!/usr/bin/env python3
"""
Experiment F: Controlled Mechanism Diagnostics & Forensic Policy Audits.

Directly resolves every remaining methodological question from Codex audit:
  Part 1 (`scaling`):
    - Clean single-plane 2D logistic rotational drift model matching Proposition 2 EXACTLY!
    - Paired RNG seeds across ALL 8 drift rates delta in
      {0.0, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016} x 3 seeds!
    - Fixed test timestamp t = t_eval (ZERO test-horizon staleness!).
    - Transparently reports ALL 8 drift rates (both pre-aliasing monotonic regime AND
      periodic re-alignment regime when delta*W >= 2*pi!).

  Part 2 (`pure_recur`):
    - Controlled Pure Conditional Recurring Drift where P(X) = N(0, I_6) is STRICTLY
      STATIONARY while P_t(Y|X) switches cyclically A -> B -> A -> B every 1500 rows!
    - Measures exact regime-retrieval hit rate, standalone accuracy/NLL, and inside-ensemble
      gain of ConceptProbe vs CovOnly vs RandomPast (explaining WHY CovOnly competes on
      covariate-coupled real streams while ConceptProbe wins under pure conditional recurrence!).

  Part 3 (`forensic`):
    - CURE_Dedup vs Legacy-Duplicated CURE side-by-side on 6 real streams.
    - ADWIN Sensitivity Audit (degrade_only in {False, True} x delta in {0.0005, 0.002, 0.01}
      x reset_keep in {128, 256, 512}) on GasSensor_Drift, Rialto, Electricity, Insects_abrupt.
    - RegimeMem Batch Look-Ahead Audit (use_cur_covariates=True vs False) on 4 real streams.
"""

from __future__ import annotations

import argparse
import json
import math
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

from metrics import batch_nll, evaluate_classification
from models import build_tfm_classifier, timed_tfm_predict_proba
from policies import (
    ADWINResetPolicy,
    CUREPolicy,
    TheoreticalFixedShareAggregator,
    UniformAggregator,
    select_fifo_indices,
    select_regime_memory_indices,
)
from streams import load_classification_suite

warnings.filterwarnings("ignore")

OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expF"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# PART 1: Clean Single-Plane Matched-RNG Rotational Drift Mechanism Probe
# ---------------------------------------------------------------------------

def run_part_scaling():
    print("=== EXP F PART 1: CLEAN SINGLE-PLANE ROTATIONAL DRIFT PROBE (MATCHED RNG, ZERO STALENESS) ===", flush=True)
    clf, prov = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")

    deltas = [0.0, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016]
    windows = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    n_hist_max = 8192
    n_test = 500
    beta = 3.0
    seeds = [0, 1, 2]

    per_delta = {}
    for delta in deltas:
        w_nlls = {W: [] for W in windows}
        w_accs = {W: [] for W in windows}
        for seed in seeds:
            # EXACT same base covariates & uniform label noise across ALL delta values for this seed!
            rng = np.random.RandomState(1000 + seed)
            X_hist = rng.randn(n_hist_max, 2).astype(np.float32)
            u_hist = rng.rand(n_hist_max)
            X_test = rng.randn(n_test, 2).astype(np.float32)
            u_test = rng.rand(n_test)

            # History timestamps t = 0 .. n_hist_max - 1; fixed test timestamp t_eval = n_hist_max
            t_arr = np.arange(n_hist_max, dtype=np.float64)
            ang_h = delta * t_arr
            logits_h = beta * (np.cos(ang_h) * X_hist[:, 0] + np.sin(ang_h) * X_hist[:, 1])
            p_h = 1.0 / (1.0 + np.exp(-logits_h))
            y_hist = (u_hist < p_h).astype(np.int64)

            ang_eval = delta * float(n_hist_max)
            logits_te = beta * (math.cos(ang_eval) * X_test[:, 0] + math.sin(ang_eval) * X_test[:, 1])
            p_te = 1.0 / (1.0 + np.exp(-logits_te))
            y_test = (u_test < p_te).astype(np.int64)

            for W in windows:
                pr, _ = timed_tfm_predict_proba(clf, X_hist[-W:], y_hist[-W:], X_test, 2, sync_cuda=False)
                m = evaluate_classification(y_test, pr, 2)
                w_nlls[W].append(m["nll"])
                w_accs[W].append(m["acc"])

        mean_nlls = {str(W): float(np.mean(w_nlls[W])) for W in windows}
        std_nlls = {str(W): float(np.std(w_nlls[W], ddof=1)) for W in windows}
        mean_accs = {str(W): float(np.mean(w_accs[W])) for W in windows}
        best_W = min(windows, key=lambda w: mean_nlls[str(w)])
        # Log-parabolic interpolation around interior minimum (transparently flagged if on boundary)
        bi = windows.index(best_W)
        if 0 < bi < len(windows) - 1:
            xs = np.log([windows[bi - 1], windows[bi], windows[bi + 1]])
            ys = np.array([mean_nlls[str(windows[bi - 1])], mean_nlls[str(windows[bi])], mean_nlls[str(windows[bi + 1])]])
            coef = np.polyfit(xs, ys, 2)
            w_interp = float(np.exp(-coef[1] / (2.0 * coef[0]))) if coef[0] > 0 else float(best_W)
            is_boundary = False
        else:
            w_interp = float(best_W)
            is_boundary = True

        per_delta[str(delta)] = {
            "delta": delta,
            "mean_nlls": mean_nlls,
            "std_nlls": std_nlls,
            "mean_accs": mean_accs,
            "best_discrete_W": int(best_W),
            "interp_W": w_interp,
            "on_boundary": is_boundary,
            "total_rotation_rad_at_8192": float(delta * 8192.0),
        }
        print(
            f"  [ROT] delta={delta:7.5f} (rot@8K={delta*8192:5.2f}rad) | bestW={best_W:4d} (interp={w_interp:6.1f}) "
            f"| NLL(64)={mean_nlls['64']:.4f} NLL(512)={mean_nlls['512']:.4f} NLL(8192)={mean_nlls['8192']:.4f}",
            flush=True,
        )

    # Transparently report BOTH all positive deltas AND pre-aliasing regime (delta*8192 < 2*pi => delta <= 0.0005? No: best_W*delta < pi)
    pos_deltas = [d for d in deltas if d > 0]
    def fit_slope(d_list):
        x = np.log(np.array(d_list, dtype=np.float64))
        y = np.log(np.array([per_delta[str(d)]["interp_W"] for d in d_list], dtype=np.float64))
        slope, intercept = np.polyfit(x, y, 1)
        yhat = slope * x + intercept
        r2 = float(1.0 - np.sum((y - yhat) ** 2) / (np.sum((y - np.mean(y)) ** 2) + 1e-12))
        return {"deltas": d_list, "slope": float(slope), "r2": r2}

    fits = {
        "all_7_positive_deltas": fit_slope(pos_deltas),
        "pre_boundary_interior": fit_slope([d for d in pos_deltas if not per_delta[str(d)]["on_boundary"]]),
        "moderate_5_deltas_00025_to_004": fit_slope([0.00025, 0.0005, 0.001, 0.002, 0.004]),
    }
    print("  [FITS]", json.dumps(fits, indent=2), flush=True)
    out = {"provenance": prov, "windows": windows, "seeds": seeds, "per_delta": per_delta, "fits": fits}
    (OUT_DIR / "expF_part1_rotational_scaling.json").write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
# PART 2: Pure Conditional Recurring Drift (P(X) Strictly Stationary!)
# ---------------------------------------------------------------------------

def run_part_pure_recur():
    print("=== EXP F PART 2: PURE CONDITIONAL RECURRING DRIFT (STATIONARY P(X), CYCLIC P(Y|X)) ===", flush=True)
    clf, prov = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")

    # 3 seeds of 7,000 rows: X ~ N(0, I_6) strictly stationary!
    # Regime changes every 1,500 rows (6 batches): A -> B -> A -> B -> A
    #   Regime A: y = 1 if (w_A . x + 0.6 * x0 * x1 + eps > 0)
    #   Regime B: y = 1 if (-w_A . x - 0.6 * x0 * x1 + 0.8 * x2 * x3 + eps > 0)
    regime_len = 1500
    n_total = 7000
    warmup, B, n_steps = 1000, 250, 24
    windows = [128, 256, 512, 1024, 2048, None]

    seed_results = []
    for seed in [0, 1, 2]:
        rng = np.random.RandomState(2027 + seed)
        X = rng.randn(n_total, 6).astype(np.float32)
        wA = np.array([1.2, -1.0, 0.8, -0.6, 0.5, -0.4], dtype=np.float64)
        wB = np.array([-1.2, 1.0, -0.8, 0.6, -0.5, 0.4], dtype=np.float64)
        regimes = np.array([(i // regime_len) % 2 for i in range(n_total)], dtype=np.int64)
        eps = rng.randn(n_total) * 0.4
        logits = np.where(
            regimes == 0,
            X @ wA + 0.6 * X[:, 0] * X[:, 1] + eps,
            X @ wB - 0.6 * X[:, 0] * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + eps,
        )
        y = (logits > 0).astype(np.int64)

        exp_probs = {k: [] for k in ["W128", "W256", "W512", "W1024", "W2048", "FullGrowing", "RegMem_Concept", "RegMem_CovOnly", "RegMem_Random"]}
        hit_rates = {"RegMem_Concept": [], "RegMem_CovOnly": [], "RegMem_Random": []}
        y_batches = []

        for step in range(n_steps):
            s = warmup + step * B
            e = s + B
            Xh, yh = X[:s], y[:s]
            Xc, yc = X[s:e], y[s:e]
            cur_reg = int(regimes[s])
            y_batches.append(yc)

            for ename, w in zip(["W128", "W256", "W512", "W1024", "W2048", "FullGrowing"], windows):
                idx = select_fifo_indices(s, w)
                pr, _ = timed_tfm_predict_proba(clf, Xh[idx], yh[idx], Xc, 2, sync_cuda=False)
                exp_probs[ename].append(pr)

            rec_X, rec_y = Xh[-B:], yh[-B:]
            for ename, rmode in [("RegMem_Concept", "concept_probe"), ("RegMem_CovOnly", "cov_only"), ("RegMem_Random", "random_past")]:
                idx_m, _ = select_regime_memory_indices(
                    Xh, yh, Xc, rec_X, rec_y, mode=rmode, chunk_size=B, n_past_chunks=3,
                    rng=np.random.RandomState(seed * 100 + step),
                )
                # Hit rate on strictly older retrieved rows (excluding recent B rows)
                older = idx_m[idx_m < s - B]
                if len(older) > 0 and s >= 2 * regime_len:
                    hit_rates[ename].append(float(np.mean(regimes[older] == cur_reg)))
                pr, _ = timed_tfm_predict_proba(clf, Xh[idx_m], yh[idx_m], Xc, 2, sync_cuda=False)
                exp_probs[ename].append(pr)

        yt = np.concatenate(y_batches)
        bank6_k = ["W128", "W256", "W512", "W1024", "W2048", "FullGrowing"]

        def replay(keys, agg_cls, **kw):
            agg = agg_cls(len(keys), **kw)
            ps = []
            for step in range(n_steps):
                sp = [exp_probs[k][step] for k in keys]
                ps.append(agg.predict_proba(sp))
                agg.update(np.array([batch_nll(y_batches[step], sp[i], 2) for i in range(len(keys))]))
            return evaluate_classification(yt, np.vstack(ps), 2)

        m = {k: evaluate_classification(yt, np.vstack(exp_probs[k]), 2) for k in exp_probs}
        m["Bank6_Equal"] = replay(bank6_k, UniformAggregator)
        m["Bank6_FS_Theory"] = replay(bank6_k, TheoreticalFixedShareAggregator, alpha=0.04, eta=1.0)
        m["Bank7_Concept_FS"] = replay(bank6_k + ["RegMem_Concept"], TheoreticalFixedShareAggregator, alpha=0.04, eta=1.0)
        m["Bank7_CovOnly_FS"] = replay(bank6_k + ["RegMem_CovOnly"], TheoreticalFixedShareAggregator, alpha=0.04, eta=1.0)
        m["Bank7_Random_FS"] = replay(bank6_k + ["RegMem_Random"], TheoreticalFixedShareAggregator, alpha=0.04, eta=1.0)
        hr = {k: float(np.mean(v)) if v else float("nan") for k, v in hit_rates.items()}
        seed_results.append({"seed": seed, "metrics": m, "retrieval_hit_rate": hr})

    # Average across 3 seeds
    mkeys = list(seed_results[0]["metrics"].keys())
    summary = {
        k: {
            "acc_mean": float(np.mean([r["metrics"][k]["acc"] for r in seed_results])),
            "nll_mean": float(np.mean([r["metrics"][k]["nll"] for r in seed_results])),
        }
        for k in mkeys
    }
    hr_summary = {k: float(np.mean([r["retrieval_hit_rate"][k] for r in seed_results])) for k in ["RegMem_Concept", "RegMem_CovOnly", "RegMem_Random"]}
    print("  [PURE-RECUR HIT RATE]", json.dumps(hr_summary, indent=2), flush=True)
    for k in ["FullGrowing", "W128", "RegMem_Concept", "RegMem_CovOnly", "RegMem_Random", "Bank6_FS_Theory", "Bank7_Concept_FS", "Bank7_CovOnly_FS", "Bank7_Random_FS"]:
        print(f"  [PURE-RECUR] {k:20s} | Acc={summary[k]['acc_mean']:.4f} NLL={summary[k]['nll_mean']:.4f}", flush=True)

    out = {"provenance": prov, "summary": summary, "retrieval_hit_rate_mean": hr_summary, "seeds": seed_results}
    (OUT_DIR / "expF_part2_pure_conditional_recurrence.json").write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
# PART 3: Forensic Audits (CURE Dedup vs Buggy, ADWIN Sensitivity, Batch Look-Ahead)
# ---------------------------------------------------------------------------

def run_part_forensic():
    print("=== EXP F PART 3: FORENSIC POLICY AUDITS (CURE DEDUP, ADWIN SENSITIVITY, LOOK-AHEAD) ===", flush=True)
    clf, prov = build_tfm_classifier("tabiclv2", n_estimators=4, device="cuda")

    # 3A. CURE Deduplicated vs Legacy Duplicated
    streams_cure = load_classification_suite(
        max_n=7000, warmup=1000,
        subset=["Rialto", "Electricity", "GasSensor_Drift", "Insects_abrupt", "Insects_gradual", "House16H_IID"],
    )
    cure_audit = {}
    for st in streams_cure:
        X, y, C = st["X"], st["y"], st["n_classes"]
        cure_audit[st["name"]] = {}
        for tag, legacy in [("CURE_Dedup", False), ("CURE_Legacy_Dups", True)]:
            pol = CUREPolicy(budget=1024, recent_keep=256, legacy_allow_dups=legacy)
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
            cure_audit[st["name"]][tag] = {
                "metrics": m,
                "mean_unique_rows": float(np.mean(pol.unique_row_counts)),
                "mean_duplicates": float(np.mean(pol.duplicate_counts)),
            }
        a, b = cure_audit[st["name"]]["CURE_Dedup"], cure_audit[st["name"]]["CURE_Legacy_Dups"]
        print(
            f"  [CURE-AUDIT] {st['name']:18s} | Dedup={a['metrics']['acc']:.4f} (uniq={a['mean_unique_rows']:.0f}) "
            f"vs LegacyDup={b['metrics']['acc']:.4f} (uniq={b['mean_unique_rows']:.0f}, dups={b['mean_duplicates']:.0f})",
            flush=True,
        )

    # 3B. ADWIN Directional vs Symmetric Sensitivity Sweep
    streams_adw = [s for s in streams_cure if s["name"] in ("GasSensor_Drift", "Rialto", "Electricity", "Insects_abrupt")]
    adw_audit = {}
    for st in streams_adw:
        X, y, C = st["X"], st["y"], st["n_classes"]
        adw_audit[st["name"]] = {}
        for deg in [False, True]:
            for delta in [0.0005, 0.002, 0.01]:
                for keep in [128, 256, 512]:
                    # Keep grid focused: sweep delta at keep=256, and keep at delta=0.002
                    if delta != 0.002 and keep != 256:
                        continue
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
                    adw_audit[st["name"]][tag] = {
                        "metrics": m,
                        "n_resets": int(pol.n_resets),
                        "n_suppressed": int(pol.n_suppressed_improvements),
                        "mean_ctx_len": float(np.mean(pol.ctx_lengths)),
                    }
        g = adw_audit[st["name"]]
        print(
            f"  [ADW-AUDIT] {st['name']:16s} | Sym(0.002,256)={g['Sym_d0.002_k256']['metrics']['acc']:.4f}(r={g['Sym_d0.002_k256']['n_resets']},nll={g['Sym_d0.002_k256']['metrics']['nll']:.3f}) "
            f"| DegOnly(0.002,256)={g['DegOnly_d0.002_k256']['metrics']['acc']:.4f}(r={g['DegOnly_d0.002_k256']['n_resets']},sup={g['DegOnly_d0.002_k256']['n_suppressed']},nll={g['DegOnly_d0.002_k256']['metrics']['nll']:.3f})",
            flush=True,
        )

    # 3C. RegimeMem Batch Look-Ahead Audit (use_cur_covariates=True vs False)
    lookahead_audit = {}
    for st in streams_adw:
        X, y, C = st["X"], st["y"], st["n_classes"]
        lookahead_audit[st["name"]] = {}
        for mode in ["concept_probe", "cov_only"]:
            for use_cur in [True, False]:
                tag = f"{mode}_{'BatchCurX' if use_cur else 'StrictCausalPastX'}"
                preds, yt_l = [], []
                for step in range(24):
                    s = 1000 + step * 250
                    e = s + 250
                    idx_m, _ = select_regime_memory_indices(
                        X[:s], y[:s], X[s:e], X[s-250:s], y[s-250:s],
                        mode=mode, chunk_size=250, n_past_chunks=3, use_cur_covariates=use_cur,
                    )
                    pr, _ = timed_tfm_predict_proba(clf, X[:s][idx_m], y[:s][idx_m], X[s:e], C, sync_cuda=False)
                    preds.append(pr); yt_l.append(y[s:e])
                lookahead_audit[st["name"]][tag] = evaluate_classification(np.concatenate(yt_l), np.vstack(preds), C)
        la = lookahead_audit[st["name"]]
        print(
            f"  [LOOKAHEAD] {st['name']:16s} | Concept(CurX={la['concept_probe_BatchCurX']['acc']:.4f}, PastX={la['concept_probe_StrictCausalPastX']['acc']:.4f}) "
            f"| CovOnly(CurX={la['cov_only_BatchCurX']['acc']:.4f}, PastX={la['cov_only_StrictCausalPastX']['acc']:.4f})",
            flush=True,
        )

    out = {"provenance": prov, "cure_audit": cure_audit, "adwin_audit": adw_audit, "lookahead_audit": lookahead_audit}
    (OUT_DIR / "expF_part3_forensic_audits.json").write_text(json.dumps(out, indent=2))
    print("=== EXP F PART 3 SAVED ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, required=True, choices=["scaling", "pure_recur", "forensic"])
    args = parser.parse_args()
    if args.part == "scaling":
        run_part_scaling()
    elif args.part == "pure_recur":
        run_part_pure_recur()
    else:
        run_part_forensic()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
