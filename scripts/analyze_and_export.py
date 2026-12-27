#!/usr/bin/env python3
"""
Single Source of Truth: Statistical Audit, Exact Sign-Permutation Wilcoxon + Holm-Bonferroni,
and Full Friedman-Nemenyi Rank Analysis.

Reads ONLY raw unrounded JSONs from `vldb_eab/results/` (or $VLDB_EAB_RESULTS_DIR) so
transcription errors are impossible. Outputs:
  - `results/audit_stats.json` (all exact means, exact two-sided Wilcoxon p-values with
    tie-aware exact sign-permutation DP, Holm-corrected p-values across All-18, Non-Insects-12,
    Insects-6, and Family-Equal-Weighted-13, plus 16-method, 27-method, and 34-method Friedman ranks).
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results")))


def load_json(p: Path):
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _exact_wilcoxon_perm_pvalue(diffs: Union[np.ndarray, Sequence[Fraction]]) -> float:
    """
    Exact two-sided Wilcoxon signed-rank p-value via integer DP over all 2^m sign assignments
    on midranks (ranks scaled by 2 so half-integer tied ranks become exact integers).
    Supports both float arrays and exact `Fraction` sequences (so exact rational ties are
    never split by IEEE-754 rounding).
    """
    if isinstance(diffs, np.ndarray):
        nz = [float(v) for v in diffs if v != 0.0]
        m = len(nz)
        if m == 0:
            return 1.0
        if m > 30:
            raise ValueError(f"Exact DP expects m <= 30; got m={m}")
        ranks = rankdata(np.abs(np.asarray(nz, dtype=np.float64)), method="average")
        ranks2 = [int(round(2.0 * r)) for r in ranks]
    else:
        nz = [v for v in diffs if v != 0]
        m = len(nz)
        if m == 0:
            return 1.0
        if m > 30:
            raise ValueError(f"Exact DP expects m <= 30; got m={m}")
        mags = [abs(v) for v in nz]
        order = sorted(range(m), key=lambda i: mags[i])
        ranks2 = [0] * m
        i = 0
        while i < m:
            j = i
            while j + 1 < m and mags[order[j + 1]] == mags[order[i]]:
                j += 1
            # 1-indexed ranks i+1 .. j+1 have average (i + j + 2) / 2, so 2*rank = i + j + 2
            r2 = i + j + 2
            for pos in range(i, j + 1):
                ranks2[order[pos]] = r2
            i = j + 1

    total_r2 = sum(ranks2)
    w_plus2 = sum(r2 for r2, d in zip(ranks2, nz) if d > 0)
    w_minus2 = total_r2 - w_plus2
    obs_min2 = min(w_plus2, w_minus2)

    # DP: dist[s] = number of sign subsets with positive-rank sum == s
    dp: Dict[int, int] = {0: 1}
    for r2 in ranks2:
        nxt = defaultdict(int, dp)
        for s, cnt in dp.items():
            nxt[s + r2] += cnt
        dp = nxt

    tail_cnt = sum(cnt for s, cnt in dp.items() if s <= obs_min2)
    p_two = min(1.0, (2.0 * tail_cnt) / float(1 << m))
    return float(p_two)


def wilcoxon_paired(
    x: List[float],
    y: List[float],
    higher_better: bool = True,
    n_test_list: Optional[List[int]] = None,
    exact_x: Optional[Sequence[Fraction]] = None,
    exact_y: Optional[Sequence[Fraction]] = None,
) -> Dict:
    """
    Exact two-sided Wilcoxon signed-rank test + win/tie/loss + mean delta.
    When `exact_x`/`exact_y` (or `n_test_list` for integer-count accuracy) is provided,
    computes exact rational `Fraction` differences before midranking so floating-point
    representation noise cannot break exact ties (including Family-13 Insects mean).
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"Invalid paired input lengths: {len(a)} vs {len(b)}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Non-finite values in wilcoxon_paired inputs")

    if exact_x is not None and exact_y is not None:
        if len(exact_x) != len(a) or len(exact_y) != len(b):
            raise ValueError("exact_x/exact_y lengths must match x/y")
        exact_diffs: List[Fraction] = [
            (xa - yb) if higher_better else (yb - xa)
            for xa, yb in zip(exact_x, exact_y)
        ]
        wins = sum(1 for d in exact_diffs if d > 0)
        losses = sum(1 for d in exact_diffs if d < 0)
        ties = sum(1 for d in exact_diffs if d == 0)
        p_two = _exact_wilcoxon_perm_pvalue(exact_diffs)
    elif n_test_list is not None:
        ns = np.asarray(n_test_list, dtype=np.float64)
        ca = np.rint(a * ns)
        cb = np.rint(b * ns)
        if np.max(np.abs(ca - a * ns)) > 1e-4 or np.max(np.abs(cb - b * ns)) > 1e-4:
            raise ValueError("n_test_list does not yield exact integer counts for accuracy values")
        exact_diffs = []
        for c_ai, c_bi, ni in zip(ca, cb, ns):
            delta_cnt = int(c_ai) - int(c_bi) if higher_better else int(c_bi) - int(c_ai)
            exact_diffs.append(Fraction(delta_cnt, int(round(ni))))
        wins = sum(1 for d in exact_diffs if d > 0)
        losses = sum(1 for d in exact_diffs if d < 0)
        ties = sum(1 for d in exact_diffs if d == 0)
        p_two = _exact_wilcoxon_perm_pvalue(exact_diffs)
    else:
        diff_raw = (a - b) if higher_better else (b - a)
        diff_clean = np.where(np.abs(diff_raw) < 1e-12, 0.0, diff_raw)
        wins = int(np.sum(diff_clean > 0))
        losses = int(np.sum(diff_clean < 0))
        ties = int(np.sum(diff_clean == 0))
        p_two = _exact_wilcoxon_perm_pvalue(diff_clean)

    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_delta": float(np.mean(a - b)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n": int(len(a)),
        "p_two_sided": p_two,
    }


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def _nemenyi_q_alpha(K: int, alpha: float = 0.05) -> float:
    """Exact Nemenyi critical value q_alpha / sqrt(2) for K methods using studentized range."""
    if K < 2:
        raise ValueError(f"Need K >= 2 for Friedman-Nemenyi, got {K}")
    return float(studentized_range.ppf(1.0 - alpha, K, np.inf) / math.sqrt(2.0))


def friedman_nemenyi(matrix: np.ndarray, names: List[str], higher_better: bool = True) -> Dict:
    """
    matrix: shape (N_datasets, K_methods).
    Returns Friedman chi2, p-value, average ranks (1 = best), and exact Nemenyi CD (alpha=0.05).
    """
    N, K = matrix.shape
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Non-finite values in Friedman matrix")
    ranks = np.zeros_like(matrix, dtype=np.float64)
    for i in range(N):
        vals = -matrix[i] if higher_better else matrix[i]
        ranks[i] = rankdata(vals, method="average")
    avg_ranks = np.mean(ranks, axis=0)
    stat, pval = friedmanchisquare(*[matrix[:, j] for j in range(K)])
    q = _nemenyi_q_alpha(K, alpha=0.05)
    cd = float(q * math.sqrt(K * (K + 1) / (6.0 * N)))
    return {
        "N": int(N),
        "K": int(K),
        "chi2": float(stat),
        "p_value": float(pval),
        "q_005": float(q),
        "cd_005": cd,
        "avg_ranks": {names[j]: float(avg_ranks[j]) for j in range(K)},
    }


def main():
    expA = load_json(RES / "expA" / "expA_all_22_streams.json")
    expB = load_json(RES / "expB" / "expB_aggregation_matrix.json")
    expH1 = load_json(RES / "expH" / "expH_part1_cure_sf_and_faithful.json")
    expI3 = load_json(RES / "expI" / "expI_part3_srp_nativecat_drift.json")
    expJ1 = load_json(RES / "expJ" / "expJ_part1_cure_original_and_dualfifo256.json")
    if expA is None or expB is None:
        raise FileNotFoundError("Missing expA_all_22_streams.json or expB_aggregation_matrix.json")

    # Merge Exp A + Exp B (+ Exp H1 CURE-Quantile + Exp I3 River SRP + Exp J1 CURE-Original & DualFIFO 256+768)
    expB_by_name = {r["name"]: r for r in expB["streams"]}
    fc_by_name = expH1["faithful_cure_22_streams"] if expH1 is not None else {}
    srp_by_name = expI3["river_srp_22_streams"] if expI3 is not None else {}
    co_by_name = expJ1["cure_original_tau03_22_streams"] if expJ1 is not None else {}
    cn_by_name = expJ1["cure_original_norm05_22_streams"] if expJ1 is not None else {}
    df256_by_name = expJ1["dualfifo_256_768_22_streams"] if expJ1 is not None else {}
    unified = []
    for row in expA:
        name = row["name"]
        m_all = dict(row["metrics"])
        if name in expB_by_name:
            for ak, av in expB_by_name[name]["aggregators"].items():
                m_all[ak] = av["metrics"]
        if name in fc_by_name:
            m_all["CURE_Faithful"] = fc_by_name[name]["metrics"]
        if name in srp_by_name:
            m_all["River_SRP"] = srp_by_name[name]["metrics"]
        if name in co_by_name:
            m_all["CURE_Original_tau03"] = co_by_name[name]["metrics"]
        if name in cn_by_name:
            m_all["CURE_Original_norm05"] = cn_by_name[name]["metrics"]
        if name in df256_by_name:
            m_all["DualFIFO_256_768"] = df256_by_name[name]["metrics"]
        n_test = int(row["n_steps"]) * int(row.get("batch_size", 250))
        unified.append({
            "name": name,
            "group": row["group"],
            "family": row["family"],
            "is_iid": row["is_iid"],
            "n_steps": int(row["n_steps"]),
            "n_test": n_test,
            "n_features": int(row["n_features"]),
            "n_classes": int(row["n_classes"]),
            "metrics": m_all,
            "diagnostics": row["diagnostics"],
            "latency": row["latency"],
            "avg_ctx_rows": row["avg_ctx_rows"],
        })

    non_ins = [r for r in unified if r["group"] == "non_insects_drifting"]
    ins = [r for r in unified if r["group"] == "insects_taxonomy"]
    all_dr = non_ins + ins
    iid = [r for r in unified if r["group"] == "stationary_iid"]

    primary_methods = [
        "Frozen", "FullGrowing", "W128", "W256", "W512", "W1024", "W2048",
        "MC_Bag", "ExpDecay_250", "ExpDecay_1000", "DualFIFO", "DualFIFO_256_768",
        "CURE_Original_tau03", "CURE_Original_norm05", "CURE_Faithful", "CURE_Dedup",
        "ADWIN_Sym", "ADWIN_DegradeOnly", "Bank6_RollingVal_Select",
        "Bounded3_Equal", "Bounded3_FS_Theory", "Bounded4_FS_Theory",
        "Bank6_Equal", "Bank6_Hedge_eta1", "Bank6_FS_Theory_a004",
        "Bank6_DiscHedge_g090", "Bank6_AdaFS_Heuristic", "Bank6_LogPool_FS",
        "Bank7_Concept_FS_Theory", "Bank7_CovOnly_FS_Theory", "Bank7_Random_FS_Theory",
        "River_ARF", "River_SRP", "LGBM_Full", "LGBM_W1024", "MH_LGBM_FS",
        "CatBoost_Full", "CatBoost_W1024", "MH_CatBoost_FS",
    ]

    # Exact 34 methods shown in Table 2 (includes FIFO-256, DualFIFO 256+768, CURE-Original Eq.8, CURE-Quantile, River SRP)
    table1_34_methods = [
        "Frozen", "FullGrowing", "W128", "W256", "W512", "W1024", "W2048",
        "MC_Bag", "ExpDecay_250", "DualFIFO", "DualFIFO_256_768",
        "CURE_Original_tau03", "CURE_Faithful", "CURE_Dedup",
        "ADWIN_Sym", "ADWIN_DegradeOnly",
        "Bank6_RollingVal_Select", "Bounded3_Equal", "Bounded3_FS_Theory", "Bounded4_FS_Theory",
        "Bank6_Equal", "Bank6_Hedge_eta1", "Bank6_FS_Theory_a004", "Bank6_AdaFS_Heuristic",
        "Bank7_Concept_FS_Theory", "Bank7_CovOnly_FS_Theory",
        "River_ARF", "River_SRP", "LGBM_Full", "LGBM_W1024", "MH_LGBM_FS",
        "CatBoost_Full", "CatBoost_W1024", "MH_CatBoost_FS",
    ]

    def summarize(grp):
        out = {}
        for m in primary_methods:
            if all(m in r["metrics"] for r in grp):
                out[m] = {}
                for k in ["acc", "f1", "auc", "nll", "brier", "ece"]:
                    if all(k in r["metrics"][m] and np.isfinite(r["metrics"][m][k]) for r in grp):
                        out[m][k] = float(np.mean([r["metrics"][m][k] for r in grp]))
        return out

    s_ni = summarize(non_ins)
    s_in = summarize(ins)
    s_all = summarize(all_dr)
    s_iid = summarize(iid)
    s_fam = {}
    for m in s_ni:
        s_fam[m] = {
            k: float((len(non_ins) * s_ni[m][k] + s_in[m][k]) / (len(non_ins) + 1.0))
            for k in s_ni[m]
            if k in s_in[m]
        }

    # Build 13-family collapsed pseudo-records (12 non-Insects + 1 exact rational mean Insects family)
    def _acc_fraction(rec: Dict, method_name: str) -> Fraction:
        nt = int(rec["n_test"])
        val = float(rec["metrics"][method_name]["acc"])
        cnt = int(round(val * nt))
        if abs(cnt - val * nt) > 1e-4:
            raise ValueError(f"Non-integer accuracy count for {rec['name']} / {method_name}: {val} * {nt}")
        return Fraction(cnt, nt)

    insects_collapsed = {
        "name": "Insects_FamilyMean",
        "n_test": None,
        "metrics": {
            m: {
                k: float(np.mean([r["metrics"][m][k] for r in ins]))
                for k in ["acc", "f1", "nll", "brier", "ece"]
            }
            for m in primary_methods
        },
        "exact_acc": {
            m: sum((_acc_fraction(r, m) for r in ins), Fraction(0)) / len(ins)
            for m in primary_methods
        },
    }
    fam13 = non_ins + [insects_collapsed]

    def _exact_acc_seq(grp: List[Dict], method_name: str) -> List[Fraction]:
        seq: List[Fraction] = []
        for r in grp:
            if "exact_acc" in r:
                seq.append(r["exact_acc"][method_name])
            else:
                seq.append(_acc_fraction(r, method_name))
        return seq

    comp_baselines = [
        "Frozen", "FullGrowing", "W128", "W256", "W512", "W1024", "W2048",
        "MC_Bag", "ExpDecay_250", "DualFIFO", "DualFIFO_256_768",
        "CURE_Original_tau03", "CURE_Faithful", "CURE_Dedup", "ADWIN_Sym", "ADWIN_DegradeOnly",
        "Bank6_RollingVal_Select", "Bank6_Equal", "Bank6_Hedge_eta1", "Bank6_AdaFS_Heuristic",
        "River_ARF", "River_SRP", "LGBM_Full", "MH_LGBM_FS", "CatBoost_Full", "MH_CatBoost_FS",
    ]
    tests = {}
    for grp_tag, grp in [
        ("all18", all_dr),
        ("non_insects12", non_ins),
        ("insects6", ins),
        ("family13", fam13),
    ]:
        tests[grp_tag] = {}
        for ref_m in ["Bank6_FS_Theory_a004", "Bounded3_FS_Theory", "Bank6_Equal"]:
            acc_tests, nll_tests = {}, {}
            p_acc_raw, p_nll_raw = {}, {}
            ex_ref = _exact_acc_seq(grp, ref_m)
            for bm in comp_baselines:
                if bm == ref_m:
                    continue
                ta = wilcoxon_paired(
                    [r["metrics"][ref_m]["acc"] for r in grp],
                    [r["metrics"][bm]["acc"] for r in grp],
                    higher_better=True,
                    exact_x=ex_ref,
                    exact_y=_exact_acc_seq(grp, bm),
                )
                tn = wilcoxon_paired(
                    [r["metrics"][ref_m]["nll"] for r in grp],
                    [r["metrics"][bm]["nll"] for r in grp],
                    higher_better=False,
                    n_test_list=None,
                )
                acc_tests[bm] = ta
                nll_tests[bm] = tn
                p_acc_raw[bm] = ta["p_two_sided"]
                p_nll_raw[bm] = tn["p_two_sided"]
            acc_holm = holm_bonferroni(p_acc_raw)
            nll_holm = holm_bonferroni(p_nll_raw)
            for bm in acc_tests:
                acc_tests[bm]["p_holm"] = acc_holm[bm]
                nll_tests[bm]["p_holm"] = nll_holm[bm]
            tests[grp_tag][ref_m] = {"acc": acc_tests, "nll": nll_tests}

    # Pre-specified 16 primary diverse policies (used in Figure 2b)
    fn_methods_16 = [
        "FullGrowing", "W128", "W512", "W1024", "W2048",
        "MC_Bag", "ExpDecay_250", "DualFIFO", "CURE_Dedup", "ADWIN_DegradeOnly",
        "Bank6_RollingVal_Select", "Bounded3_FS_Theory", "Bank6_Equal",
        "Bank6_FS_Theory_a004", "MH_CatBoost_FS", "River_ARF",
    ]

    def run_fn(grp, methods, metric, higher_better):
        mat = np.array([[r["metrics"][m][metric] for m in methods] for r in grp], dtype=np.float64)
        return friedman_nemenyi(mat, methods, higher_better)

    # Empirical tail-risk metrics vs per-stream oracle single window (All-18 & 13-family LOFO)
    oracle_wins = ["W128", "W256", "W512", "W1024", "W2048", "FullGrowing"]
    oracle_acc = {r["name"]: max(r["metrics"][w]["acc"] for w in oracle_wins) for r in all_dr}
    tail_risk = {}
    for m in primary_methods:
        if all(m in r["metrics"] for r in all_dr):
            deltas_18 = sorted(100.0 * (r["metrics"][m]["acc"] - oracle_acc[r["name"]]) for r in all_dr)
            ins_reg = float(np.mean([100.0 * (r["metrics"][m]["acc"] - oracle_acc[r["name"]]) for r in ins]))
            fam13_regs = sorted([100.0 * (r["metrics"][m]["acc"] - oracle_acc[r["name"]]) for r in non_ins] + [ins_reg])
            lofo_w1 = [min(fam13_regs[:i] + fam13_regs[i + 1 :]) for i in range(len(fam13_regs))]
            tail_risk[m] = {
                "mean_pp": float(np.mean(deltas_18)),
                "median_pp": float(np.median(deltas_18)),
                "worst1_pp": float(deltas_18[0]),
                "worst3_pp": float(np.mean(deltas_18[:3])),
                "cvar20_ceil4_pp": float(np.mean(deltas_18[:4])),
                "fam13_worst1_pp": float(fam13_regs[0]),
                "lofo_worst1_range_pp": [float(min(lofo_w1)), float(max(lofo_w1))],
            }

    audit = {
        "n_non_insects": len(non_ins),
        "n_insects": len(ins),
        "n_all_drifting": len(all_dr),
        "n_iid": len(iid),
        "summary_non_insects_12": s_ni,
        "summary_insects_6": s_in,
        "summary_all_drifting_18": s_all,
        "summary_family_weighted_13": s_fam,
        "summary_iid_4": s_iid,
        "empirical_tail_risk_vs_oracle18": tail_risk,
        "wilcoxon_holm": tests,
        "friedman_all18_acc": run_fn(all_dr, fn_methods_16, "acc", True),
        "friedman_all18_nll": run_fn(all_dr, fn_methods_16, "nll", False),
        "friedman_non_insects12_acc": run_fn(non_ins, fn_methods_16, "acc", True),
        "friedman_non_insects12_nll": run_fn(non_ins, fn_methods_16, "nll", False),
        "friedman_all18_table34_acc": run_fn(all_dr, table1_34_methods, "acc", True),
        "friedman_all18_table34_nll": run_fn(all_dr, table1_34_methods, "nll", False),
        "friedman_all18_all39_acc": run_fn(all_dr, primary_methods, "acc", True),
        "friedman_all18_all39_nll": run_fn(all_dr, primary_methods, "nll", False),
    }
    (RES / "audit_stats.json").write_text(json.dumps(audit, indent=2))
    print("=== STATISTICAL AUDIT SAVED -> results/audit_stats.json ===", flush=True)

    # Print crisp console verification
    for grp_tag in ["all18", "family13", "non_insects12"]:
        print(f"\n--- EXACT WILCOXON+HOLM ({grp_tag}: Bank6_FS_Theory_a004 vs key baselines) ---")
        for bm in ["FullGrowing", "W256", "W1024", "W2048", "DualFIFO", "DualFIFO_256_768", "CURE_Original_tau03", "CURE_Faithful", "CURE_Dedup", "ExpDecay_250", "ADWIN_DegradeOnly", "LGBM_Full", "MH_LGBM_FS", "CatBoost_Full", "MH_CatBoost_FS", "River_ARF", "River_SRP"]:
            ta = tests[grp_tag]["Bank6_FS_Theory_a004"]["acc"][bm]
            tn = tests[grp_tag]["Bank6_FS_Theory_a004"]["nll"][bm]
            print(f"  vs {bm:18s} | Acc p={ta['p_two_sided']:.5f} (Holm={ta['p_holm']:.5f}, W/T/L={ta['wins']}/{ta['ties']}/{ta['losses']}) | NLL p={tn['p_two_sided']:.5f} (Holm={tn['p_holm']:.5f})")


if __name__ == "__main__":
    main()
