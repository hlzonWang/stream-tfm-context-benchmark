"""
Comprehensive Evaluation & System Diagnostics Metrics for PVLDB EA&B.
Computes exact unrounded predictive metrics, per-class OvR AUC, calibration,
online dynamic regret (exact DP), unified-normalization Jensen diversity,
and latency/VRAM summaries with explicit input validation.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, r2_score, roc_auc_score


def evaluate_classification(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_classes: int,
) -> Dict[str, float]:
    """Compute exact unrounded classification metrics with strict shape/finite validation."""
    y_true = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if len(y_true) == 0 or p.shape != (len(y_true), int(n_classes)):
        raise ValueError(f"Invalid shapes: y_true={y_true.shape}, probs={p.shape}, C={n_classes}")
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite probabilities detected in evaluate_classification.")
    if int(np.min(y_true)) < 0 or int(np.max(y_true)) >= int(n_classes):
        raise ValueError(f"y_true out of range [0, {n_classes - 1}].")

    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    p = p / (p.sum(axis=1, keepdims=True) + 1e-12)
    preds = np.argmax(p, axis=1)

    acc = float(accuracy_score(y_true, preds))
    # Fixed global label set macro-F1 over present classes (standard sklearn average='macro')
    f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    nll = float(log_loss(y_true, p, labels=list(range(n_classes))))

    y_oh = np.zeros((len(y_true), n_classes), dtype=np.float64)
    y_oh[np.arange(len(y_true)), y_true] = 1.0
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))

    # 15-bin top-label Expected Calibration Error (ECE)
    conf = np.max(p, axis=1)
    correct = (preds == y_true).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 16)
    for bi in range(15):
        lo, hi = bins[bi], bins[bi + 1]
        mask = (conf > lo) & (conf <= hi) if bi > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(y_true)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    # Exact per-class OvR AUC over all classes with both positive & negative instances
    # (avoids mutating probabilities via sub-renormalization and avoids 2-class 2D p_sub bug!)
    if n_classes == 2:
        if len(np.unique(y_true)) == 2:
            auc = float(roc_auc_score(y_true, p[:, 1]))
        else:
            auc = float("nan")
    else:
        class_aucs = []
        for c in range(n_classes):
            y_bin = (y_true == c).astype(np.int64)
            if 0 < int(np.sum(y_bin)) < len(y_true):
                class_aucs.append(float(roc_auc_score(y_bin, p[:, c])))
        auc = float(np.mean(class_aucs)) if class_aucs else float("nan")

    return {
        "acc": acc,
        "f1": f1,
        "auc": auc,
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
    }


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    warmup_std: float,
) -> Dict[str, float]:
    """Compute strictly causal regression metrics normalized by warmup target std."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0 or y_true.shape != y_pred.shape:
        raise ValueError(f"Invalid regression shapes: {y_true.shape} vs {y_pred.shape}")
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    nrmse = float(rmse / (warmup_std + 1e-8))
    r2 = float(r2_score(y_true, y_pred)) if float(np.var(y_true)) > 1e-12 else float("nan")
    return {
        "rmse": rmse,
        "mae": mae,
        "nrmse": nrmse,
        "r2": r2,
    }


def batch_nll(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Exact batch-average negative log-likelihood (nats) with probability smoothing floor 1e-6."""
    y_true = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p = p / (p.sum(axis=1, keepdims=True) + 1e-12)
    idx = np.arange(len(y_true))
    return float(-np.mean(np.log(p[idx, y_true])))


def compute_dynamic_regret_stats(
    agg_batch_nlls: np.ndarray,
    expert_batch_nlls: np.ndarray,
) -> Dict[str, float]:
    """
    Compute online regret diagnostics over T steps:
      - static_regret: sum_t l_t(agg) - min_k sum_t l_t(k)
      - dynamic_oracle_regret (unconstrained S=T-1): sum_t l_t(agg) - sum_t min_k l_t(k)
      - dynamic_regret_S{s}: exact DP optimal piecewise-constant comparator with <= s switches.
    """
    agg = np.asarray(agg_batch_nlls, dtype=np.float64)
    E = np.asarray(expert_batch_nlls, dtype=np.float64)
    if E.ndim != 2 or E.shape[0] == 0 or E.shape[1] == 0 or len(agg) != E.shape[0]:
        raise ValueError(f"Invalid regret inputs: agg={agg.shape}, E={E.shape}")
    T, K = E.shape
    cum_agg = float(np.sum(agg))
    best_static = float(np.min(np.sum(E, axis=0)))
    best_dyn_unconstrained = float(np.sum(np.min(E, axis=1)))

    out = {
        "cum_nll_agg": cum_agg,
        "cum_nll_best_static": best_static,
        "static_regret": cum_agg - best_static,
        "dynamic_regret_unconstrained": cum_agg - best_dyn_unconstrained,
        "avg_static_regret": (cum_agg - best_static) / T,
    }
    for max_s in [1, 2, 4]:
        dp = np.full((max_s + 1, K), np.inf, dtype=np.float64)
        dp[0, :] = E[0, :]
        for t in range(1, T):
            new_dp = np.full((max_s + 1, K), np.inf, dtype=np.float64)
            for s in range(max_s + 1):
                stay = dp[s, :]
                if s > 0:
                    prev_min = float(np.min(dp[s - 1, :]))
                    best_prev = np.minimum(stay, prev_min)
                else:
                    best_prev = stay
                new_dp[s, :] = best_prev + E[t, :]
            dp = new_dp
        best_s = float(np.min(dp))
        out[f"dynamic_regret_S{max_s}"] = cum_agg - best_s
    return out


def compute_ensemble_diversity(
    expert_probs_list: List[np.ndarray],
    y_true: np.ndarray,
) -> Dict[str, float]:
    """
    Measure pairwise predictive disagreement, error correlation, and EXACT Jensen
    ambiguity gain (mean_k NLL(p_k) - NLL(mean_k p_k) >= 0) on identically normalized
    simplex probability vectors.
    """
    K = len(expert_probs_list)
    y_true = np.asarray(y_true, dtype=np.int64)
    N = len(y_true)
    if K == 0 or N == 0:
        raise ValueError("Empty expert_probs_list or y_true in compute_ensemble_diversity.")

    # Normalize every expert onto the exact same smoothed simplex BEFORE computing both individual & mean NLL
    norm_probs = []
    for p in expert_probs_list:
        pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        pc = pc / (pc.sum(axis=1, keepdims=True) + 1e-12)
        norm_probs.append(pc)

    preds = [np.argmax(p, axis=1) for p in norm_probs]
    errs = [(pr != y_true).astype(np.float64) for pr in preds]
    disagree_vals, err_corr_vals = [], []
    for i in range(K):
        for j in range(i + 1, K):
            disagree_vals.append(float(np.mean(preds[i] != preds[j])))
            ei, ej = errs[i], errs[j]
            if np.std(ei) > 1e-8 and np.std(ej) > 1e-8:
                err_corr_vals.append(float(np.corrcoef(ei, ej)[0, 1]))

    idx = np.arange(N)
    exp_nlls = [float(-np.mean(np.log(pc[idx, y_true]))) for pc in norm_probs]
    p_eq = np.mean(norm_probs, axis=0)  # Exact convex combination of simplex rows -> already sums to 1!
    eq_nll = float(-np.mean(np.log(np.clip(p_eq[idx, y_true], 1e-12, 1.0))))
    jensen_gain = float(np.mean(exp_nlls) - eq_nll)

    return {
        "pairwise_disagreement": float(np.mean(disagree_vals)) if disagree_vals else 0.0,
        "pairwise_error_corr": float(np.mean(err_corr_vals)) if err_corr_vals else float("nan"),
        "mean_expert_nll": float(np.mean(exp_nlls)),
        "equal_ensemble_nll": eq_nll,
        "jensen_diversity_gain_nll": jensen_gain,
    }


def summarize_latency_stats(step_times_s: List[float], batch_size: int) -> Dict[str, float]:
    """Summarize wall-clock step latency distribution and throughput (rows/sec)."""
    arr = np.asarray(step_times_s, dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("Empty step_times_s in summarize_latency_stats.")
    total_s = float(np.sum(arr))
    total_rows = int(len(arr) * batch_size)
    return {
        "total_s": total_s,
        "mean_ms": float(np.mean(arr) * 1000.0),
        "p50_ms": float(np.percentile(arr, 50) * 1000.0),
        "p95_ms": float(np.percentile(arr, 95) * 1000.0),
        "p99_ms": float(np.percentile(arr, 99) * 1000.0),
        "last5_mean_ms": float(np.mean(arr[-5:]) * 1000.0) if len(arr) >= 5 else float(np.mean(arr) * 1000.0),
        "throughput_rows_per_s": float(total_rows / max(total_s, 1e-9)),
    }
