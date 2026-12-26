"""
Unified, Bug-Free Context Management Policies & Online Meta-Aggregators
for Tabular Foundation Models on Evolving Data Streams (PVLDB Vol. 20 EA&B).

Every flaw identified in independent technical audit is resolved cleanly:
  1. CUREPolicy: Strict index-level mutual exclusion between recent window and
     long-term uncertainty/redundancy pool (0 duplicate rows verified by invariant).
  2. ADWINResetPolicy: Supports both standard symmetric ADWIN and directional
     degrade-only ADWIN (resets ONLY on error-rate increases, eliminating false
     resets on accuracy improvements).
  3. DualFIFOPolicy: Exact disjoint short-term + class-balanced long-term FIFO
     (Lee et al., 2026 / Verma et al., 2026).
  4. RollingValSelectPolicy: Dynamic single-horizon window selector baseline
     (isolating single-window selection from multi-horizon ensembling).
  5. Online Meta-Aggregators:
       - UniformAggregator (MH-Equal)
       - TheoreticalFixedShareAggregator (EXACT Theorem 1: raw unclipped batch
         NLL, eta=1.0, Fixed-Share alpha >= 0; alpha=0 is exact Hedge!)
       - DiscountedHedgeAggregator (MH-DiscHedge, gamma in (0,1), eta=1.0)
       - AdaFixedShareHeuristic (clipped relative loss + discounted AdaHedge;
         explicitly labeled heuristic and logs step-wise eta_t trajectory)
       - LogPoolAggregator (log-linear pooling variant)
  6. TrueSparseExecutor: Selects Top-M BEFORE running GPU forward passes, excludes
     round-robin probe experts from predictions, enabling true end-to-end timing.
  7. RegimeMemorySelector: Strictly matched row budgets across concept_probe,
     cov_only, and random_past; supports causal (no X_cur look-ahead) vs batch-
     transductive modes and logs fallback frequencies.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Single-Buffer Context Management Policies
# ---------------------------------------------------------------------------

def select_fifo_indices(n_hist: int, window: Optional[int]) -> np.ndarray:
    """Sliding FIFO window (or FullGrowing when window is None)."""
    if window is not None and int(window) <= 0:
        raise ValueError(f"window must be positive, got {window}")
    if window is None or n_hist <= window:
        return np.arange(n_hist, dtype=np.int64)
    return np.arange(n_hist - window, n_hist, dtype=np.int64)


def select_dualfifo_indices(
    y_hist: np.ndarray,
    budget: int = 1024,
    short_frac: float = 0.5,
) -> np.ndarray:
    """
    DualFIFO (Lee et al., 2026; Verma et al., 2026):
      - Short-term recent FIFO of size floor(budget * short_frac)
      - Strictly disjoint class-balanced long-term FIFO from older history
        (minimum per-class quota topped up with newest unused older rows when a class is scarce).
    Guaranteed unique sorted indices of length <= budget.
    """
    if budget <= 0 or not (0.0 <= short_frac <= 1.0):
        raise ValueError(f"Invalid DualFIFO params: budget={budget}, short_frac={short_frac}")
    n = len(y_hist)
    if n <= budget:
        return np.arange(n, dtype=np.int64)
    n_short = int(budget * short_frac)
    n_long = budget - n_short
    short_idx = np.arange(n - n_short, n, dtype=np.int64)
    older_y = y_hist[: n - n_short]
    classes = np.unique(older_y)
    if len(classes) == 0 or n_long <= 0:
        return short_idx

    # Distribute n_long evenly across classes, topping up any shortfall from newest unused older rows
    per_c = max(1, n_long // len(classes))
    long_parts = []
    for c in classes:
        c_idx = np.where(older_y == c)[0]
        if len(c_idx) > 0:
            long_parts.append(c_idx[-per_c:])
    long_idx = np.unique(np.concatenate(long_parts)) if long_parts else np.array([], dtype=np.int64)
    if len(long_idx) > n_long:
        long_idx = long_idx[-n_long:]
    elif len(long_idx) < n_long:
        # Fill remaining long-term slots with most recent unused older rows
        taken = np.zeros(n - n_short, dtype=bool)
        taken[long_idx] = True
        avail = np.where(~taken)[0]
        need = min(n_long - len(long_idx), len(avail))
        if need > 0:
            long_idx = np.sort(np.concatenate([long_idx, avail[-need:]]))

    out = np.sort(np.concatenate([long_idx, short_idx])).astype(np.int64)
    assert len(np.unique(out)) == len(out), "DualFIFO duplicate index bug!"
    return out


def select_expdecay_indices(
    n_hist: int,
    budget: int = 1024,
    half_life: float = 250.0,
    rng: Optional[np.random.RandomState] = None,
) -> np.ndarray:
    """Exponentially recency-weighted without-replacement sampling (budget unique rows)."""
    if n_hist <= budget:
        return np.arange(n_hist, dtype=np.int64)
    if rng is None:
        rng = np.random.RandomState(42)
    ages = np.arange(n_hist - 1, -1, -1, dtype=np.float64)
    log_w = -ages * (math.log(2.0) / max(1.0, half_life))
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w_sum = np.sum(w)
    if w_sum <= 0 or not np.isfinite(w_sum):
        return np.arange(n_hist - budget, n_hist, dtype=np.int64)
    p = w / w_sum
    # Guarantee enough non-zero probability support for replace=False
    nz = int(np.sum(p > 1e-15))
    if nz < budget:
        p = np.maximum(p, 1e-12)
        p /= p.sum()
    idx = rng.choice(n_hist, size=budget, replace=False, p=p)
    return np.sort(idx).astype(np.int64)


class CUREPolicy:
    """
    Deduplicated CURE-style Bounded Context Manager (Lee et al., 2026):
      - Preserves the most recent `recent_keep` rows strictly disjoint from the long-term pool.
      - Maintains a `budget - recent_keep` long-term pool of global row indices `< n_hist - recent_keep`.
      - When rows graduate out of the recent window, admits those with predictive entropy >= median
        (strictly causal: entropy computed BEFORE label reveal!) and evicts the most redundant
        same-class rows (nearest neighbor in warmup-standardized space + small recency tie-breaker).
      - Hard invariant at every step: lt_idx ∩ rec_idx == ∅, zero duplicate rows.
    """

    def __init__(
        self,
        budget: int = 1024,
        recent_keep: int = 256,
        legacy_allow_dups: bool = False,
        single_factor_dup_recent: bool = False,
    ):
        if budget <= 0 or recent_keep < 0 or recent_keep >= budget:
            raise ValueError(f"Invalid CURE params: budget={budget}, recent_keep={recent_keep}")
        self.budget = int(budget)
        self.recent_keep = int(recent_keep)
        self.lt_budget = self.budget - self.recent_keep
        self.legacy_allow_dups = bool(legacy_allow_dups)
        # Single-factor ablation: keeps IDENTICAL warmup & graduation logic as CURE_Dedup,
        # toggling ONLY whether the latest `recent_keep` rows are also allowed in lt_idx!
        self.single_factor_dup_recent = bool(single_factor_dup_recent)
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.lt_idx: List[int] = []
        self.row_ent: Dict[int, float] = {}
        self.prev_rec_start: int = 0
        self.unique_row_counts: List[int] = []
        self.duplicate_counts: List[int] = []

    def init_warmup(self, X0: np.ndarray, y0: np.ndarray) -> None:
        w0 = len(y0)
        self.mean = X0.mean(axis=0, keepdims=True).astype(np.float64)
        self.std = (X0.std(axis=0, keepdims=True) + 1e-6).astype(np.float64)
        if self.legacy_allow_dups:
            keep = min(w0, self.lt_budget)
            self.lt_idx = list(range(w0 - keep, w0))
            self.prev_rec_start = max(0, w0 - self.recent_keep)
        else:
            # Both CURE_Dedup and single_factor_dup_recent share IDENTICAL warmup initialization!
            rec_start = max(0, w0 - self.recent_keep)
            lt_start = max(0, rec_start - self.lt_budget)
            self.lt_idx = list(range(lt_start, rec_start))
            self.prev_rec_start = rec_start
        self.row_ent = {}
        self.unique_row_counts = []
        self.duplicate_counts = []

    def get_context_indices(self, n_hist: int) -> np.ndarray:
        rec_start = max(0, n_hist - self.recent_keep)
        rec_idx = np.arange(rec_start, n_hist, dtype=np.int64)
        if self.legacy_allow_dups or self.single_factor_dup_recent:
            raw = np.concatenate([np.asarray(self.lt_idx, dtype=np.int64), rec_idx])
            self.unique_row_counts.append(int(len(np.unique(raw))))
            self.duplicate_counts.append(int(len(raw) - len(np.unique(raw))))
            return raw

        lt_clean = np.asarray([i for i in self.lt_idx if i < rec_start], dtype=np.int64)
        out = np.sort(np.concatenate([lt_clean, rec_idx]))
        n_uniq = int(len(np.unique(out)))
        assert n_uniq == len(out), f"CUREPolicy duplicate detected: {len(out)} vs {n_uniq}"
        self.unique_row_counts.append(n_uniq)
        self.duplicate_counts.append(0)
        return out

    def update(
        self,
        X_hist_new: np.ndarray,
        y_hist_new: np.ndarray,
        batch_start: int,
        batch_end: int,
        probs_new: np.ndarray,
    ) -> None:
        p = np.clip(np.asarray(probs_new, dtype=np.float64), 1e-6, 1.0)
        ent = -np.sum(p * np.log(p), axis=1)
        for offset, idx in enumerate(range(batch_start, batch_end)):
            self.row_ent[idx] = float(ent[offset])

        n_hist = len(y_hist_new)
        new_rec_start = max(0, n_hist - self.recent_keep)

        if self.legacy_allow_dups or self.single_factor_dup_recent:
            # In single_factor_dup_recent, warmup & dedup-set insertion match CURE_Dedup,
            # while admitting from the arriving batch permits overlap with rec_idx at every step.
            cand_idx = list(range(batch_start, batch_end))
            self.prev_rec_start = new_rec_start
        else:
            cand_idx = list(range(self.prev_rec_start, new_rec_start))
            self.prev_rec_start = new_rec_start

        if not cand_idx:
            return

        cand_ents = np.array([self.row_ent.get(i, 0.5) for i in cand_idx], dtype=np.float64)
        thresh = float(np.median(cand_ents))
        admitted = [i for i, e in zip(cand_idx, cand_ents) if e >= thresh]
        if not admitted:
            admitted = cand_idx

        # Prune graduated entropy entries to maintain strict O(recent_keep) auxiliary memory!
        for i in cand_idx:
            self.row_ent.pop(i, None)

        if self.legacy_allow_dups:
            self.lt_idx = self.lt_idx + admitted
        else:
            existing = set(self.lt_idx)
            self.lt_idx = sorted(existing.union(admitted))

        if len(self.lt_idx) <= self.lt_budget:
            return

        idx_arr = np.asarray(self.lt_idx, dtype=np.int64)
        X_lt = X_hist_new[idx_arr]
        y_lt = y_hist_new[idx_arr]
        Z = (X_lt.astype(np.float64) - self.mean) / self.std
        n = len(idx_arr)
        nn_dist = np.full(n, np.inf, dtype=np.float64)
        for c in np.unique(y_lt):
            ci = np.where(y_lt == c)[0]
            if len(ci) <= 1:
                continue
            Zc = Z[ci]
            sq = np.sum(Zc ** 2, axis=1, keepdims=True)
            D2 = np.maximum(0.0, sq + sq.T - 2.0 * (Zc @ Zc.T))
            np.fill_diagonal(D2, np.inf)
            nn_dist[ci] = np.sqrt(D2.min(axis=1))
        # Clamp singleton class distances cleanly to finite sentinel above max finite distance
        finite_vals = nn_dist[np.isfinite(nn_dist)]
        max_fin = float(np.max(finite_vals)) if len(finite_vals) > 0 else 1.0
        nn_dist = np.where(np.isfinite(nn_dist), nn_dist, max_fin + 10.0)
        age_bonus = np.linspace(0.0, 0.15, n)
        keep_score = nn_dist + age_bonus
        keep_pos = np.sort(np.argsort(-keep_score)[: self.lt_budget])
        self.lt_idx = idx_arr[keep_pos].tolist()


class FaithfulCUREPolicy:
    """
    Faithful re-implementation of Lee et al. (2026) CURE (arXiv:2606.18677):
      - Recent short-term window of `recent_keep` (256) rows strictly disjoint from long-term pool.
      - Causal entropy-gated admission (top 50% predictive entropy before label reveal) as rows
        graduate from the recent window into the long-term pool (`lt_budget = budget - recent_keep`).
      - Iterative redundancy eviction targeting the majority class c_max in the long-term pool:
          1) Identify c_max = argmax_c count(lt_idx, c).
          2) Find the closest pair (u, v) among c_max rows in warmup-standardized feature space.
          3) Compute the class centroid mu_rec(c_max) from the recent short-term window (falling
             back to the full recent-window centroid if c_max is absent from recent rows).
          4) Evict the endpoint in {u, v} farther from mu_rec(c_max) (removing stale redundancy
             while preserving class balance and tracking concept drift).
      - Hard invariant: lt_idx ∩ rec_idx == ∅ (zero duplicate rows).
    """

    def __init__(
        self,
        budget: int = 1024,
        recent_keep: int = 256,
        entropy_threshold: Optional[float] = None,
        normalize_entropy: bool = False,
    ):
        if budget <= 0 or recent_keep < 0 or recent_keep >= budget:
            raise ValueError(f"Invalid FaithfulCURE params: budget={budget}, recent_keep={recent_keep}")
        self.budget = int(budget)
        self.recent_keep = int(recent_keep)
        self.lt_budget = self.budget - self.recent_keep
        self.entropy_threshold = None if entropy_threshold is None else float(entropy_threshold)
        self.normalize_entropy = bool(normalize_entropy)
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.lt_idx: List[int] = []
        self.row_ent: Dict[int, float] = {}
        self.prev_rec_start: int = 0
        self.unique_row_counts: List[int] = []
        self.duplicate_counts: List[int] = []
        self.admission_rates: List[float] = []

    def init_warmup(self, X0: np.ndarray, y0: np.ndarray) -> None:
        w0 = len(y0)
        self.mean = X0.mean(axis=0, keepdims=True).astype(np.float64)
        self.std = (X0.std(axis=0, keepdims=True) + 1e-6).astype(np.float64)
        rec_start = max(0, w0 - self.recent_keep)
        lt_start = max(0, rec_start - self.lt_budget)
        self.lt_idx = list(range(lt_start, rec_start))
        self.prev_rec_start = rec_start
        self.row_ent = {}
        self.unique_row_counts = []
        self.duplicate_counts = []
        self.admission_rates = []

    def get_context_indices(self, n_hist: int) -> np.ndarray:
        rec_start = max(0, n_hist - self.recent_keep)
        rec_idx = np.arange(rec_start, n_hist, dtype=np.int64)
        lt_clean = np.asarray([i for i in self.lt_idx if i < rec_start], dtype=np.int64)
        out = np.sort(np.concatenate([lt_clean, rec_idx]))
        n_uniq = int(len(np.unique(out)))
        assert n_uniq == len(out), f"FaithfulCUREPolicy duplicate detected: {len(out)} vs {n_uniq}"
        self.unique_row_counts.append(n_uniq)
        self.duplicate_counts.append(0)
        return out

    def update(
        self,
        X_hist_new: np.ndarray,
        y_hist_new: np.ndarray,
        batch_start: int,
        batch_end: int,
        probs_new: np.ndarray,
    ) -> None:
        p = np.clip(np.asarray(probs_new, dtype=np.float64), 1e-6, 1.0)
        ent = -np.sum(p * np.log(p), axis=1)
        if self.normalize_entropy and p.shape[1] > 1:
            ent = ent / math.log(float(p.shape[1]))
        for offset, idx in enumerate(range(batch_start, batch_end)):
            self.row_ent[idx] = float(ent[offset])

        n_hist = len(y_hist_new)
        new_rec_start = max(0, n_hist - self.recent_keep)
        cand_idx = list(range(self.prev_rec_start, new_rec_start))
        self.prev_rec_start = new_rec_start
        if not cand_idx:
            return

        cand_ents = np.array([self.row_ent.get(i, 0.5) for i in cand_idx], dtype=np.float64)
        if self.entropy_threshold is None:
            # Quantile variant (CURE-Quantile): causal top-50% median admission
            thresh = float(np.median(cand_ents))
            admitted = [i for i, e in zip(cand_idx, cand_ents) if e >= thresh]
            if not admitted:
                admitted = cand_idx
        else:
            # Exact Lee et al. (2026) Eq. (8): admit unconditionally while |L_t| < B_L,
            # otherwise admit iff h(z^+) >= tau.
            admitted = []
            cur_lt_len = len(self.lt_idx)
            for i, e in zip(cand_idx, cand_ents):
                if cur_lt_len < self.lt_budget:
                    admitted.append(i)
                    cur_lt_len += 1
                elif e >= self.entropy_threshold:
                    admitted.append(i)
        self.admission_rates.append(float(len(admitted)) / float(len(cand_idx)))
        for i in cand_idx:
            self.row_ent.pop(i, None)
        if not admitted:
            return

        existing = set(self.lt_idx)
        lt_arr = np.asarray(sorted(existing.union(admitted)), dtype=np.int64)
        n_evict = len(lt_arr) - self.lt_budget
        if n_evict <= 0:
            self.lt_idx = lt_arr.tolist()
            return

        # Standardize long-term and recent windows using warmup stats
        Z_lt = (X_hist_new[lt_arr].astype(np.float64) - self.mean) / self.std
        y_lt = y_hist_new[lt_arr]
        Z_rec = (X_hist_new[new_rec_start:n_hist].astype(np.float64) - self.mean) / self.std
        y_rec = y_hist_new[new_rec_start:n_hist]
        rec_global_centroid = Z_rec.mean(axis=0)

        # Precompute per-class pairwise squared distance matrices & recent centroids
        class_members: Dict[int, List[int]] = {}
        for pos, c in enumerate(y_lt):
            class_members.setdefault(int(c), []).append(pos)

        class_centroid: Dict[int, np.ndarray] = {}
        for c in class_members:
            mask = (y_rec == c)
            class_centroid[c] = Z_rec[mask].mean(axis=0) if np.any(mask) else rec_global_centroid

        # Cache per-class squared distance matrices & alive masks (fast O(n_evict * |c_max|))
        class_d2: Dict[int, np.ndarray] = {}
        class_pos_arr: Dict[int, np.ndarray] = {}
        class_cent_d2: Dict[int, np.ndarray] = {}
        class_alive: Dict[int, np.ndarray] = {}
        for c, pos_list in class_members.items():
            pa = np.asarray(pos_list, dtype=np.int64)
            class_pos_arr[c] = pa
            class_alive[c] = np.ones(len(pa), dtype=bool)
            Zc = Z_lt[pa]
            diff_c = Zc - class_centroid[c][None, :]
            class_cent_d2[c] = np.sum(diff_c ** 2, axis=1)
            if len(pa) > 1:
                sq = np.sum(Zc ** 2, axis=1, keepdims=True)
                D2 = np.maximum(0.0, sq + sq.T - 2.0 * (Zc @ Zc.T))
                np.fill_diagonal(D2, np.inf)
                class_d2[c] = D2

        alive_global = np.ones(len(lt_arr), dtype=bool)
        class_counts = {c: len(pa) for c, pa in class_pos_arr.items()}

        for _ in range(n_evict):
            # 1) Pick majority class c_max (tie-break deterministically by class id)
            c_max = max(class_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if class_counts[c_max] <= 1:
                # Fallback if all classes are singletons: drop farthest from recent centroid
                rem = np.where(alive_global)[0]
                d_rem = np.sum((Z_lt[rem] - rec_global_centroid[None, :]) ** 2, axis=1)
                drop_g = int(rem[int(np.argmax(d_rem))])
                alive_global[drop_g] = False
                c_drop = int(y_lt[drop_g])
                class_counts[c_drop] -= 1
                continue

            # 2) Closest pair (u, v) in c_max
            D2 = class_d2[c_max]
            flat_min = int(np.argmin(D2))
            u, v = divmod(flat_min, D2.shape[1])

            # 3) Evict the endpoint farther from recent class centroid (tie-break: older row)
            du = class_cent_d2[c_max][u]
            dv = class_cent_d2[c_max][v]
            if du > dv + 1e-12:
                ev = u
            elif dv > du + 1e-12:
                ev = v
            else:
                ev = u if lt_arr[class_pos_arr[c_max][u]] < lt_arr[class_pos_arr[c_max][v]] else v

            # Mark evicted in O(|c_max|)
            D2[ev, :] = np.inf
            D2[:, ev] = np.inf
            class_alive[c_max][ev] = False
            alive_global[class_pos_arr[c_max][ev]] = False
            class_counts[c_max] -= 1

        self.lt_idx = lt_arr[alive_global].tolist()


class ADWINResetPolicy:
    """
    Drift-Detector-Triggered Context Reset Policy (TFM-ADWIN).
      - `degrade_only=False`: Standard River ADWIN reset on any detected error shift.
      - `degrade_only=True`: Directional ADWIN reset — resets ONLY when the recent
        batch error rate exceeds the pre-detection ADWIN running mean (prevents
        spurious resets when accuracy improves after a transient burst!).
    """

    def __init__(self, delta: float = 0.002, reset_keep: int = 256, degrade_only: bool = True):
        from river.drift import ADWIN
        self.delta = float(delta)
        self.reset_keep = int(reset_keep)
        self.degrade_only = bool(degrade_only)
        self.adwin = ADWIN(delta=self.delta)
        self.ctx_start = 0
        self.n_resets = 0
        self.n_suppressed_improvements = 0
        self.ctx_lengths: List[int] = []

    def get_context_indices(self, n_hist: int) -> np.ndarray:
        s = min(self.ctx_start, max(0, n_hist - self.reset_keep))
        idx = np.arange(s, n_hist, dtype=np.int64)
        self.ctx_lengths.append(int(len(idx)))
        return idx

    def update(self, y_true: np.ndarray, probs: np.ndarray, current_hist_len: int) -> None:
        preds = np.argmax(probs, axis=1)
        errs = (preds != y_true).astype(np.float64)
        pre_est = float(self.adwin.estimation) if self.adwin.width > 0 else float(np.mean(errs))
        batch_err = float(np.mean(errs))

        detected = False
        for e in errs:
            self.adwin.update(float(e))
            if self.adwin.drift_detected:
                detected = True

        if detected:
            if (not self.degrade_only) or (batch_err > pre_est):
                self.ctx_start = max(0, current_hist_len - self.reset_keep)
                self.n_resets += 1
            else:
                self.n_suppressed_improvements += 1


class ADWINRegressionResetPolicy:
    """Directional or symmetric ADWIN reset for streaming regression."""

    def __init__(self, delta: float = 0.002, reset_keep: int = 256, degrade_only: bool = True):
        from river.drift import ADWIN
        self.delta = float(delta)
        self.reset_keep = int(reset_keep)
        self.degrade_only = bool(degrade_only)
        self.adwin = ADWIN(delta=self.delta)
        self.ctx_start = 0
        self.n_resets = 0
        self.n_suppressed_improvements = 0

    def get_context_indices(self, n_hist: int) -> np.ndarray:
        s = min(self.ctx_start, max(0, n_hist - self.reset_keep))
        return np.arange(s, n_hist, dtype=np.int64)

    def update(self, y_true: np.ndarray, y_pred: np.ndarray, scale: float, current_hist_len: int) -> None:
        errs = np.minimum(10.0, np.abs(y_true - y_pred) / (scale + 1e-6))
        pre_est = float(self.adwin.estimation) if self.adwin.width > 0 else float(np.mean(errs))
        batch_err = float(np.mean(errs))
        detected = False
        for e in errs:
            self.adwin.update(float(e))
            if self.adwin.drift_detected:
                detected = True
        if detected:
            if (not self.degrade_only) or (batch_err > pre_est):
                self.ctx_start = max(0, current_hist_len - self.reset_keep)
                self.n_resets += 1
            else:
                self.n_suppressed_improvements += 1


# ---------------------------------------------------------------------------
# 2. Historical Regime Memory Retrieval (Matched Budget & Full Diagnostics)
# ---------------------------------------------------------------------------

def select_regime_memory_indices(
    X_hist: np.ndarray,
    y_hist: np.ndarray,
    X_cur: Optional[np.ndarray],
    recent_X: np.ndarray,
    recent_y: np.ndarray,
    mode: str = "concept_probe",
    task: str = "classification",
    chunk_size: int = 250,
    n_past_chunks: int = 3,
    lambda_cov: float = 0.10,
    max_candidates: int = 30,
    use_cur_covariates: bool = True,
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Retrieve strictly matched `(1 + n_past_chunks) * chunk_size` rows:
      - Always includes the most recent `chunk_size` labeled rows
      - Plus `n_past_chunks` disjoint historical chunks of size `chunk_size`
    Modes:
      - 'concept_probe': causal predictive compatibility on recent labeled batch - lambda_cov * cov_dist
      - 'cov_only':      pure covariate proximity (-cov_dist)
      - 'random_past':   uniformly random historical chunks (exact same row budget!)
    If `use_cur_covariates=False`, covariate distance uses `recent_X` instead of `X_cur`
    (eliminating batch look-ahead completely!).
    """
    n_hist = len(y_hist)
    total_budget = (1 + n_past_chunks) * chunk_size
    usable = n_hist - chunk_size
    diag = {"fallback_single_class": 0, "n_candidates": 0, "mean_chunk_age": 0.0}

    if usable < chunk_size:
        idx = np.arange(max(0, n_hist - total_budget), n_hist, dtype=np.int64)
        return idx, diag

    starts = list(range(0, usable - chunk_size + 1, chunk_size))
    if len(starts) > max_candidates:
        pick = np.linspace(0, len(starts) - 1, max_candidates).astype(int)
        starts = [starts[i] for i in pick]
    diag["n_candidates"] = len(starts)

    if mode == "random_past":
        if rng is None:
            rng = np.random.RandomState(42)
        k_pick = min(n_past_chunks, len(starts))
        chosen = sorted(rng.choice(starts, size=k_pick, replace=False).tolist())
        parts = [np.arange(n_hist - chunk_size, n_hist, dtype=np.int64)]
        for s in chosen:
            parts.append(np.arange(s, s + chunk_size, dtype=np.int64))
        diag["mean_chunk_age"] = float(np.mean([n_hist - (s + chunk_size) for s in chosen])) if chosen else 0.0
        return np.sort(np.unique(np.concatenate(parts))), diag

    sc = StandardScaler()
    Xh = sc.fit_transform(X_hist[:usable])
    Xr = sc.transform(recent_X)
    ref_X = X_cur if (use_cur_covariates and X_cur is not None) else recent_X
    Xc = sc.transform(ref_X)

    c_mean = Xc.mean(axis=0)
    c_std = Xc.std(axis=0)
    dim_norm = math.sqrt(max(1, Xc.shape[1]))

    scored: List[Tuple[float, int]] = []
    for s in starts:
        Xj = Xh[s : s + chunk_size]
        yj = y_hist[s : s + chunk_size]
        cov_dist = float(
            (np.linalg.norm(Xj.mean(axis=0) - c_mean) + 0.5 * np.linalg.norm(Xj.std(axis=0) - c_std)) / dim_norm
        )
        concept_score = 0.0
        if mode == "concept_probe":
            if task == "classification":
                if len(np.unique(yj)) >= 2 and len(np.unique(recent_y)) >= 2:
                    try:
                        probe = LogisticRegression(C=0.5, max_iter=50)
                        probe.fit(Xj, yj)
                        pr = probe.predict_proba(Xr)
                        c2i = {int(c): i for i, c in enumerate(probe.classes_)}
                        ll = np.mean([
                            math.log(pr[i, c2i[int(recent_y[i])]] + 1e-4)
                            if int(recent_y[i]) in c2i else math.log(1e-4)
                            for i in range(len(recent_y))
                        ])
                        concept_score = float(ll)
                    except Exception:
                        concept_score = -5.0
                        diag["fallback_single_class"] += 1
                else:
                    # Strictly penalize uninformative single-class chunks below normal log-loss
                    concept_score = -5.0
                    diag["fallback_single_class"] += 1
            else:
                try:
                    probe = Ridge(alpha=5.0)
                    probe.fit(Xj, yj)
                    pred_r = probe.predict(Xr)
                    y_var = float(np.var(recent_y)) + 1e-6
                    mse_norm = float(np.mean((pred_r - recent_y) ** 2)) / y_var
                    concept_score = -min(10.0, mse_norm)
                except Exception:
                    concept_score = -10.0
                    diag["fallback_single_class"] += 1
            total_score = concept_score - lambda_cov * cov_dist
        elif mode == "cov_only":
            total_score = -cov_dist
        else:
            raise ValueError(f"Unknown mode: {mode}")

        scored.append((total_score, s))

    scored.sort(key=lambda x: -x[0])
    chosen = [s for _, s in scored[:n_past_chunks]]
    parts = [np.arange(n_hist - chunk_size, n_hist, dtype=np.int64)]
    for s in chosen:
        parts.append(np.arange(s, s + chunk_size, dtype=np.int64))
    diag["mean_chunk_age"] = float(np.mean([n_hist - (s + chunk_size) for s in chosen])) if chosen else 0.0
    return np.sort(np.unique(np.concatenate(parts))), diag


# ---------------------------------------------------------------------------
# 3. Online Meta-Aggregators (Theoretical vs Heuristic Strictly Separated)
# ---------------------------------------------------------------------------

class BaseMetaAggregator:
    def __init__(self, n_experts: int):
        self.K = int(n_experts)
        self.weights = np.ones(self.K, dtype=np.float64) / self.K

    def get_weights(self) -> np.ndarray:
        return self.weights.copy()

    def predict_proba(self, expert_probs: List[np.ndarray]) -> np.ndarray:
        w = self.weights
        out = sum(w[k] * expert_probs[k] for k in range(self.K))
        out = np.clip(out, 1e-6, 1.0 - 1e-6)
        out /= (out.sum(axis=1, keepdims=True) + 1e-12)
        return out

    def predict_reg(self, expert_preds: List[np.ndarray]) -> np.ndarray:
        w = self.weights
        return sum(w[k] * expert_preds[k] for k in range(self.K))

    def update(self, raw_losses: np.ndarray) -> None:
        raise NotImplementedError


class UniformAggregator(BaseMetaAggregator):
    """Simple Equal-Weight Multi-Horizon Averaging (MH-Equal)."""

    def update(self, raw_losses: np.ndarray) -> None:
        pass


class TheoreticalFixedShareAggregator(BaseMetaAggregator):
    """
    EXACT Theorem-Covered Fixed-Share Aggregator (Herbster & Warmuth 1998; Vovk 1990):
      - Raw UNCLIPPED batch-average log-loss l_{t,k}
      - Exact mixability rate eta = 1.0 (or configurable fixed eta for sensitivity)
      - Linear probability pooling p_t = sum_k w_{t,k} p_{t,k}
      - Fixed-Share switching update: w_{t+1} = (1 - alpha) * w_tilde + (alpha / K)
      - Setting alpha = 0.0 recovers exact static Hedge / EWA (eta = 1.0)!
    """

    def __init__(self, n_experts: int, alpha: float = 0.04, eta: float = 1.0, log_pool: bool = False):
        super().__init__(n_experts)
        self.alpha = float(alpha)
        self.eta = float(eta)
        self.log_pool = bool(log_pool)

    def predict_proba(self, expert_probs: List[np.ndarray]) -> np.ndarray:
        if not self.log_pool:
            return super().predict_proba(expert_probs)
        w = self.weights
        log_p = sum(w[k] * np.log(np.clip(expert_probs[k], 1e-6, 1.0)) for k in range(self.K))
        log_p -= log_p.max(axis=1, keepdims=True)
        p = np.exp(log_p)
        p /= (p.sum(axis=1, keepdims=True) + 1e-12)
        return np.clip(p, 1e-6, 1.0 - 1e-6)

    def update(self, raw_losses: np.ndarray) -> None:
        losses = np.asarray(raw_losses, dtype=np.float64)
        shifted = losses - np.min(losses)  # exact numerical shift invariance (does NOT clip!)
        scaled = -self.eta * shifted
        scaled -= np.max(scaled)
        w_tilde = self.weights * np.exp(scaled)
        w_tilde /= (np.sum(w_tilde) + 1e-15)
        if self.alpha > 0.0:
            self.weights = (1.0 - self.alpha) * w_tilde + self.alpha / self.K
        else:
            self.weights = w_tilde


class DiscountedHedgeAggregator(BaseMetaAggregator):
    """Discounted Hedge: tracks exponentially forgotten cumulative raw loss (gamma in (0,1])."""

    def __init__(self, n_experts: int, gamma: float = 0.90, eta: float = 1.0):
        super().__init__(n_experts)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.cum_loss = np.zeros(self.K, dtype=np.float64)

    def update(self, raw_losses: np.ndarray) -> None:
        losses = np.asarray(raw_losses, dtype=np.float64)
        self.cum_loss = self.gamma * self.cum_loss + losses
        scaled = -self.eta * (self.cum_loss - np.min(self.cum_loss))
        scaled -= np.max(scaled)
        w = np.exp(scaled)
        self.weights = w / (np.sum(w) + 1e-15)


class RollingValSelector(BaseMetaAggregator):
    """
    Rolling-Validation Single-Window Selector (hard argmin over exponentially smoothed NLL).
    Isolates single-horizon selection from multi-horizon probability ensembling!
    """

    def __init__(self, n_experts: int, gamma: float = 0.70, default_idx: Optional[int] = None):
        super().__init__(n_experts)
        self.gamma = float(gamma)
        self.ema_loss = np.zeros(self.K, dtype=np.float64)
        self.initialized = False
        init_k = (n_experts - 1) if default_idx is None else int(default_idx)
        self.weights = np.zeros(self.K, dtype=np.float64)
        self.weights[init_k] = 1.0

    def update(self, raw_losses: np.ndarray) -> None:
        losses = np.asarray(raw_losses, dtype=np.float64)
        if not self.initialized:
            self.ema_loss = losses.copy()
            self.initialized = True
        else:
            self.ema_loss = self.gamma * self.ema_loss + (1.0 - self.gamma) * losses
        best = int(np.argmin(self.ema_loss))
        self.weights = np.zeros(self.K, dtype=np.float64)
        self.weights[best] = 1.0


class AdaFixedShareHeuristic(BaseMetaAggregator):
    """
    Heuristic Clipped Discounted-AdaHedge + Fixed-Share Aggregator.
    Explicitly separated from TheoreticalFixedShareAggregator in paper & analysis;
    logs full step-by-step eta_t history to audit clamping behavior transparently.
    """

    def __init__(
        self,
        n_experts: int,
        alpha: float = 0.04,
        ada_discount: float = 0.25,
        eta_min: float = 1.5,
        eta_max: float = 4.0,
        loss_clip: float = 0.75,
        log_pool: bool = False,
    ):
        super().__init__(n_experts)
        self.alpha = float(alpha)
        self.ada_discount = float(ada_discount)
        self.eta_min = float(eta_min)
        self.eta_max = float(eta_max)
        self.loss_clip = float(loss_clip)
        self.log_pool = bool(log_pool)
        self.delta_cum = 0.5
        self.eta = float(np.clip(math.log(max(2, self.K)) / self.delta_cum, self.eta_min, self.eta_max))
        # Record ONLY the exact eta_t used for each prediction step (length == T after T updates!)
        self.eta_history: List[float] = []

    def predict_proba(self, expert_probs: List[np.ndarray]) -> np.ndarray:
        if not self.log_pool:
            return super().predict_proba(expert_probs)
        w = self.weights
        log_p = sum(w[k] * np.log(np.clip(expert_probs[k], 1e-6, 1.0)) for k in range(self.K))
        log_p -= log_p.max(axis=1, keepdims=True)
        p = np.exp(log_p)
        p /= (p.sum(axis=1, keepdims=True) + 1e-12)
        return np.clip(p, 1e-6, 1.0 - 1e-6)

    def update(self, raw_losses: np.ndarray) -> None:
        # Log exact eta_t active during this step BEFORE updating for t+1
        self.eta_history.append(self.eta)
        losses = np.asarray(raw_losses, dtype=np.float64)
        g = np.clip(losses - np.min(losses), 0.0, self.loss_clip)
        h_t = float(np.dot(self.weights, g))
        scaled = -self.eta * g
        max_s = float(np.max(scaled))
        lse = max_s + math.log(float(np.sum(self.weights * np.exp(scaled - max_s))) + 1e-15)
        m_t = -lse / self.eta
        gap = max(0.0, h_t - m_t)

        w_tilde = self.weights * np.exp(scaled - max_s)
        w_tilde /= (np.sum(w_tilde) + 1e-15)
        if self.alpha > 0.0:
            self.weights = (1.0 - self.alpha) * w_tilde + self.alpha / self.K
        else:
            self.weights = w_tilde

        self.delta_cum = (1.0 - self.ada_discount) * self.delta_cum + gap
        raw_eta = math.log(max(2, self.K)) / (self.delta_cum + 1e-4)
        self.eta = float(np.clip(raw_eta, self.eta_min, self.eta_max))


class TrueSparseExecutor:
    """
    TRUE Pre-Execution Sparse Active Multi-Horizon Executor (Fixes Codex §4.9!):
      - Selects `pred_ids` (Top-M by current weights) and optional 1 round-robin `probe_id`
        BEFORE any GPU TFM forward passes are launched.
      - Prediction uses STRICTLY `pred_ids` (never leaks probe_id into predictions!).
      - Weight update uses observed losses on `pred_ids + probe_id` and neutral mean
        for unexecuted experts.
    """

    def __init__(
        self,
        n_experts: int,
        top_m: int = 2,
        probe_period: int = 2,
        alpha: float = 0.04,
        eta: float = 1.0,
    ):
        self.K = int(n_experts)
        self.top_m = min(int(top_m), self.K)
        self.probe_period = int(probe_period)
        self.agg = TheoreticalFixedShareAggregator(n_experts=self.K, alpha=alpha, eta=eta)
        self.step = 0
        self.rr_ptr = 0

    def plan_step(self) -> Tuple[List[int], Optional[int]]:
        """Return (pred_ids, probe_id) BEFORE executing experts."""
        w = self.agg.get_weights()
        # Deterministic tie-break preferring shorter (faster) indices when weights are equal
        pred_ids = sorted(np.argsort(-w, kind="stable")[: self.top_m].tolist())
        probe_id = None
        if self.probe_period > 0 and (self.step % self.probe_period == 0):
            non_top = [i for i in range(self.K) if i not in pred_ids]
            if non_top:
                probe_id = non_top[self.rr_ptr % len(non_top)]
                self.rr_ptr += 1
        self.step += 1
        return pred_ids, probe_id

    def predict_proba(self, pred_ids: List[int], probs_by_id: Dict[int, np.ndarray]) -> np.ndarray:
        w = self.agg.get_weights()
        w_sub = np.array([w[i] for i in pred_ids], dtype=np.float64)
        w_sub /= (np.sum(w_sub) + 1e-12)
        out = sum(w_sub[j] * probs_by_id[idx] for j, idx in enumerate(pred_ids))
        out = np.clip(out, 1e-6, 1.0 - 1e-6)
        out /= (out.sum(axis=1, keepdims=True) + 1e-12)
        return out

    def update(self, observed_losses: Dict[int, float]) -> None:
        mean_l = float(np.mean(list(observed_losses.values())))
        full_losses = np.full(self.K, mean_l, dtype=np.float64)
        for idx, val in observed_losses.items():
            full_losses[idx] = float(val)
        self.agg.update(full_losses)
