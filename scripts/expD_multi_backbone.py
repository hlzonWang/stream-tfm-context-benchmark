#!/usr/bin/env python3
"""
Experiment D: Strictly Causal Aligned Multi-Backbone Evaluation
(TabICLv2 vs TabICLv1.1 vs TabDPT) across 10 Diverse Real Streams
(6 Non-Insects + 2 Insects + 2 Stationary IID Controls).

Resolves Codex §3.4 completely:
  - Uses the EXACT SAME strictly causal `max_n=7000` preprocessing for ALL 3 backbones.
  - Explicitly logs TabDPT's effective context size and exact checkpoint provenance.
  - Evaluates FullGrowing, FIFO_128, FIFO_1024, DualFIFO, CURE_Dedup, ADWIN_DegradeOnly,
    MH_Bounded3_Eq, MH_Bounded3_FS, MH_Full6_Eq, MH_Full6_FS, MH_7_Concept, MH_7_CovOnly.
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
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import batch_nll, evaluate_classification, summarize_latency_stats
from models import build_tfm_classifier, get_peak_vram_mb, reset_peak_vram, timed_tfm_predict_proba
from policies import (
    ADWINResetPolicy,
    CUREPolicy,
    TheoreticalFixedShareAggregator,
    UniformAggregator,
    select_dualfifo_indices,
    select_fifo_indices,
    select_regime_memory_indices,
)
from streams import load_classification_suite

warnings.filterwarnings("ignore")

OUT_DIR = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results"))) / "expD"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STREAMS_10 = [
    "Rialto",
    "NOAA_Weather",
    "Electricity",
    "Airlines",
    "GasSensor_Drift",
    "EEG_Eye_State",
    "Insects_abrupt",
    "Insects_incremental_reoccurring",
    "House16H_IID",
    "Magic_IID",
]


def run_backbone_on_stream(backbone: str, tfm_clf, stream: Dict, warmup: int = 1000, batch_size: int = 250, max_steps: int = 24) -> Dict:
    t0 = time.perf_counter()
    X, y, C = stream["X"], stream["y"], stream["n_classes"]
    n_steps = min(max_steps, (len(y) - warmup) // batch_size)
    windows = [128, 256, 512, 1024, 2048, None]
    exp_names = ["W128", "W256", "W512", "W1024", "W2048", "FullGrowing"]

    exp_probs = {k: [] for k in exp_names + ["RegMem_Concept", "RegMem_CovOnly"]}
    single_probs = {k: [] for k in ["DualFIFO", "CURE_Dedup", "ADWIN_DegradeOnly"]}
    full_step_times = []
    b3_step_times = []
    max_eff_ctx_seen = 0

    cure = CUREPolicy(budget=1024, recent_keep=256, legacy_allow_dups=False)
    cure.init_warmup(X[:warmup], y[:warmup])
    adwin = ADWINResetPolicy(delta=0.002, reset_keep=256, degrade_only=True)

    reset_peak_vram()
    y_batches = []
    for step in range(n_steps):
        s = warmup + step * batch_size
        e = s + batch_size
        Xh, yh = X[:s], y[:s]
        Xc, yc = X[s:e], y[s:e]
        y_batches.append(yc)

        b3_t = 0.0
        for ename, w in zip(exp_names, windows):
            idx = select_fifo_indices(s, w)
            # For TabDPT pass full context_size=len(idx) (capped at 4096 if OOM risk on 128D)
            td_ctx = min(len(idx), 4096) if backbone == "tabdpt" else None
            if td_ctx is not None:
                max_eff_ctx_seen = max(max_eff_ctx_seen, td_ctx)
            else:
                max_eff_ctx_seen = max(max_eff_ctx_seen, len(idx))
            pr, td = timed_tfm_predict_proba(tfm_clf, Xh[idx], yh[idx], Xc, C, backbone=backbone, tabdpt_context_size=td_ctx)
            exp_probs[ename].append(pr)
            if ename == "FullGrowing":
                full_step_times.append(td["total_s"])
            if ename in ("W128", "W512", "W2048"):
                b3_t += td["total_s"]
        b3_step_times.append(b3_t)

        # Regime memory: ConceptProbe vs CovOnly (exact 1000-row budget)
        rec_X, rec_y = Xh[-batch_size:], yh[-batch_size:]
        for ename, rmode in [("RegMem_Concept", "concept_probe"), ("RegMem_CovOnly", "cov_only")]:
            idx_m, _ = select_regime_memory_indices(
                Xh, yh, Xc, rec_X, rec_y, mode=rmode, chunk_size=batch_size, n_past_chunks=3
            )
            td_ctx = min(len(idx_m), 4096) if backbone == "tabdpt" else None
            pr, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx_m], yh[idx_m], Xc, C, backbone=backbone, tabdpt_context_size=td_ctx)
            exp_probs[ename].append(pr)

        # DualFIFO
        idx_df = select_dualfifo_indices(yh, budget=1024, short_frac=0.5)
        pr_df, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx_df], yh[idx_df], Xc, C, backbone=backbone, tabdpt_context_size=1024 if backbone == "tabdpt" else None)
        single_probs["DualFIFO"].append(pr_df)

        # CURE_Dedup
        idx_c = cure.get_context_indices(s)
        pr_c, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx_c], yh[idx_c], Xc, C, backbone=backbone, tabdpt_context_size=1024 if backbone == "tabdpt" else None)
        cure.update(X[:e], y[:e], s, e, pr_c)
        single_probs["CURE_Dedup"].append(pr_c)

        # ADWIN_DegradeOnly
        idx_a = adwin.get_context_indices(s)
        td_ctx_a = min(len(idx_a), 4096) if backbone == "tabdpt" else None
        pr_a, _ = timed_tfm_predict_proba(tfm_clf, Xh[idx_a], yh[idx_a], Xc, C, backbone=backbone, tabdpt_context_size=td_ctx_a)
        adwin.update(yc, pr_a, e)
        single_probs["ADWIN_DegradeOnly"].append(pr_a)

    peak_vram = get_peak_vram_mb()
    yt = np.concatenate(y_batches)

    # Replay clean aggregators on exact same expert predictions
    def eval_bank(keys: List[str], agg_cls, **kw):
        agg = agg_cls(len(keys), **kw)
        preds = []
        for step in range(n_steps):
            sp = [exp_probs[k][step] for k in keys]
            preds.append(agg.predict_proba(sp))
            agg.update(np.array([batch_nll(y_batches[step], sp[i], C) for i in range(len(keys))]))
        return evaluate_classification(yt, np.vstack(preds), C)

    metrics = {}
    for k in exp_names + ["RegMem_Concept", "RegMem_CovOnly"]:
        metrics[k] = evaluate_classification(yt, np.vstack(exp_probs[k]), C)
    for k in single_probs:
        metrics[k] = evaluate_classification(yt, np.vstack(single_probs[k]), C)

    metrics["MH_Bounded3_Eq"] = eval_bank(["W128", "W512", "W2048"], UniformAggregator)
    metrics["MH_Bounded3_FS"] = eval_bank(["W128", "W512", "W2048"], TheoreticalFixedShareAggregator, alpha=0.04, eta=1.0)
    metrics["MH_Full6_Eq"] = eval_bank(exp_names, UniformAggregator)
    metrics["MH_Full6_FS"] = eval_bank(exp_names, TheoreticalFixedShareAggregator, alpha=0.04, eta=1.0)
    metrics["MH_Full7_Concept_FS"] = eval_bank(exp_names + ["RegMem_Concept"], TheoreticalFixedShareAggregator, alpha=0.04, eta=1.0)
    metrics["MH_Full7_CovOnly_FS"] = eval_bank(exp_names + ["RegMem_CovOnly"], TheoreticalFixedShareAggregator, alpha=0.04, eta=1.0)

    return {
        "name": stream["name"],
        "group": stream["group"],
        "is_iid": stream["is_iid"],
        "n_steps": n_steps,
        "max_effective_ctx_rows": int(max_eff_ctx_seen),
        "peak_vram_mb": float(peak_vram),
        "full_latency": summarize_latency_stats(full_step_times, batch_size),
        "b3_sum_latency_ms": float(np.mean(b3_step_times) * 1000.0),
        "wall_time_s": float(time.perf_counter() - t0),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, required=True, choices=["tabiclv2", "tabiclv1_1", "tabdpt"])
    args = parser.parse_args()

    out_path = OUT_DIR / f"expD_{args.backbone}.json"
    print(f"=== EXP D MULTI-BACKBONE ALIGNED CAUSAL: {args.backbone} ===", flush=True)
    clf, prov = build_tfm_classifier(args.backbone, n_estimators=4, device="cuda")
    streams = load_classification_suite(max_n=7000, warmup=1000, subset=STREAMS_10)

    rows = []
    for st in streams:
        ckpt_p = OUT_DIR / f"expD_{args.backbone}_{st['name']}.json"
        if ckpt_p.exists():
            r = json.loads(ckpt_p.read_text())
            rows.append(r)
            print(f"  [CACHED {args.backbone}] {st['name']}", flush=True)
            continue
        r = run_backbone_on_stream(args.backbone, clf, st)
        ckpt_p.write_text(json.dumps(r, indent=2))
        rows.append(r)
        m = r["metrics"]
        print(
            f"  [{args.backbone:10s}] {st['name']:30s} | Full={m['FullGrowing']['acc']:.4f} "
            f"W1024={m['W1024']['acc']:.4f} DualF={m['DualFIFO']['acc']:.4f} CURE={m['CURE_Dedup']['acc']:.4f} "
            f"| B3-FS={m['MH_Bounded3_FS']['acc']:.4f} MH6-Eq={m['MH_Full6_Eq']['acc']:.4f} MH6-FS={m['MH_Full6_FS']['acc']:.4f} "
            f"(ctxCap={r['max_effective_ctx_rows']}, VRAM={r['peak_vram_mb']:.0f}MB) [{r['wall_time_s']:.1f}s]",
            flush=True,
        )

    dr = [r for r in rows if not r["is_iid"]]
    ni = [r for r in rows if r["group"] == "non_insects_drifting"]
    ii = [r for r in rows if r["is_iid"]]

    def agg(grp):
        if not grp:
            return {}
        keys = list(grp[0]["metrics"].keys())
        return {k: {mk: float(np.mean([r["metrics"][k][mk] for r in grp])) for mk in ["acc", "f1", "nll", "brier"]} for k in keys}

    payload = {
        "backbone": args.backbone,
        "provenance": prov,
        "summary_non_insects_6": agg(ni),
        "summary_all_drifting_8": agg(dr),
        "summary_iid_2": agg(ii),
        "streams": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"=== EXP D ({args.backbone}) SAVED -> {out_path} ===", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
