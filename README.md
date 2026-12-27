# Reproducibility Package: Context Management for Tabular Foundation Models on Evolving Data Streams (PVLDB Vol. 20 EA&B)

This repository contains the complete, self-contained codebase, strictly causal benchmark loaders, raw unrounded JSON experiment logs, automated statistical audit scripts, figure/table generators, and LaTeX source for our PVLDB Volume 20 **Experiment, Analysis & Benchmark (EA&B)** submission.

## Directory Structure

```text
vldb_eab/
├── requirements.txt                  # Minimum compatible Python dependencies (exact freeze in docs/colab_env_versions.txt)
├── src/
│   ├── streams.py                    # 26 real-world streams (warmup-only causal preprocessing; portable cache path)
│   ├── policies.py                   # Context policies (Lee '26 CURE c_max/centroid, CURE-style, DualFIFO,
│   │                                 #   directional ADWIN, Fixed-Share Theory, Hedge, AdaFS, Sparse-M2)
│   ├── models.py                     # Instrumented CUDA-synchronized TFM & GBDT/ARF/SRP wrappers
│   └── metrics.py                    # Exact unrounded Acc, F1, OvR AUC, NLL, Brier, ECE, DP dynamic regret
├── scripts/
│   ├── expA_unified_benchmark.py     # Exp A+B: 22-stream causal benchmark + 30-aggregator replay (.json + .npz)
│   ├── export_expB_from_expA.py      # Deterministic merger for expA_all_22_streams.json & expB_aggregation_matrix.json
│   ├── expB_aggregation_matrix.py    # Standalone CPU replay over locally generated .npz expert tensors
│   ├── expC_long_streams_and_sys.py  # Exp C: Latency/VRAM anatomy, lazy KV-cache, 4x26K, batch, 5-seed
│   ├── expD_multi_backbone.py        # Exp D: Aligned causal TabICLv2 / TabICLv1.1 / TabDPT
│   ├── expE_regression_and_delay.py  # Exp E: Causal regression (obs/stripped) & true FIFO delay sweep
│   ├── expF_mechanism_probes.py      # Exp F: Single-plane rotational scaling, pure recurrence, audits
│   ├── expG_audit_supplements.py     # Exp G: 2x4 KV-cache + torch.profiler, isolated VRAM, 72-cfg ADWIN corners
│   ├── expH_ccfa_rebuttal_suite.py   # Exp H: Lee '26 CURE (22 streams), single-factor dup ablation,
│   │                                 #        multi-horizon DiffKV-R4, unstrided stride=1 26K, n_estimators=8 profiler
│   ├── expI_vldb_systems_hardening.py# Exp I: Host specs + cProfile/torch.profiler fit() root cause, 3x3 DiffKV grid,
│   │                                 #        River-SRP (22 streams), native-cat CatBoost (150/500), model-free drift, 300-batch 76K stress test
│   ├── expJ_vldb_final_hardening.py  # Exp J: Batch-prequential Lee Eq. (8) CURE + capacity-matched DualFIFO (256+768) + 10-threshold sweep,
│   │                                 #        frozen DiffKV (1024, R=4) 6-stream held-out validation, weight-reuse fit() + residual DiffKV
│   ├── expK_true_all_eager_verify.py # Exp K: True all-eager (0 cached experts) reference across all 8 I2/J2/J3 streams + changing-context/KV-refresh equivalence audit
│   ├── analyze_and_export.py         # Exact sign-permutation Wilcoxon + 26-way Holm (All-18, 13-Fam, NI-12) & Friedman (16 & 34)
│   └── generate_figures_and_tables.py# Auto-generates all 6 figures & 6 LaTeX tables directly from raw JSONs
├── docs/
│   ├── corrected_theory.md           # Complete proofs & numerical verification notes
│   └── colab_env_versions.txt        # Exact `pip freeze` from our NVIDIA L4 execution environment
├── results/                          # Full unrounded JSON logs for Exp A–K + audit_stats.json
└── paper/                            # Official PVLDB Vol. 20 LaTeX template + compiled main.pdf
```

All scripts resolve paths relative to the repository root (`Path(__file__).resolve().parents[1]`) and optionally respect `VLDB_EAB_RESULTS_DIR` and `VLDB_EAB_CACHE_DIR` environment variables (zero hardcoded `/content` or `/home` paths).

## Quick Reproduction

### 1. Regenerate All Statistics, Tables, and Figures from Raw Logs (CPU, ~5 seconds)
```bash
pip install -r requirements.txt
python scripts/export_expB_from_expA.py
python scripts/analyze_and_export.py
python scripts/generate_figures_and_tables.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### 2. Re-Run Full GPU Experiments from Scratch (NVIDIA L4 / 24 GiB GPU)
```bash
# Write fresh outputs to a clean directory (keeping shipped results/ untouched):
export VLDB_EAB_RESULTS_DIR=/tmp/vldb_eab_fresh_run

# Exp A+B: 22 real classification streams + 30-aggregator replay
# (Also writes compressed per-stream *_experts.npz tensors for standalone expB_aggregation_matrix.py replay)
python scripts/expA_unified_benchmark.py
python scripts/export_expB_from_expA.py

# Exp C: Systems anatomy, KV-cache lazy refresh, 4x 26K streams, batch & 5-seed stability
python scripts/expC_long_streams_and_sys.py --part micro
for s in Rialto Electricity Covertype Insects_incremental_reoccurring; do
  python scripts/expC_long_streams_and_sys.py --part long --stream "$s"
done
python scripts/expC_long_streams_and_sys.py --part batch
python scripts/expC_long_streams_and_sys.py --part seeds

# Exp D: Cross-backbone aligned causal evaluation
python scripts/expD_multi_backbone.py --backbone tabiclv1_1
python scripts/expD_multi_backbone.py --backbone tabdpt

# Exp E: Causal streaming regression & unified 24-batch true label delay sweep
python scripts/expE_regression_and_delay.py --part reg
python scripts/expE_regression_and_delay.py --part delay

# Exp F: Mechanism probes & forensic audits
python scripts/expF_mechanism_probes.py --part scaling
python scripts/expF_mechanism_probes.py --part pure_recur
python scripts/expF_mechanism_probes.py --part forensic

# Exp G: 2x4 KV-cache factorial + torch.profiler, subprocess-isolated VRAM, ADWIN corners
python scripts/expG_audit_supplements.py --part kv_2x4
python scripts/expG_audit_supplements.py --part isolated_vram
python scripts/expG_audit_supplements.py --part cure_adwin

# Exp H: Lee '26 CURE (all 22 streams), single-factor dup ablation,
#        multi-horizon differentiated KV-cache (DiffKV-R4), unstrided stride=1 26K, n_estimators=8 profiler
python scripts/expH_ccfa_rebuttal_suite.py --part all

# Exp I: Host specs + cProfile/torch.profiler fit() root-cause breakdown, 3x3 DiffKV grid,
#        River-SRP (22 streams), native-categorical CatBoost (150 & 500 trees), model-free drift, 300-batch 76K stress test
python scripts/expI_vldb_systems_hardening.py --part all

# Exp J: Batch-prequential Lee Eq. (8) CURE + capacity-matched DualFIFO (256+768) + 10-threshold sweep,
#        frozen DiffKV (1024, R=4) 6-stream held-out validation, weight-reuse fit() + residual DiffKV speedup
python scripts/expJ_vldb_final_hardening.py --part all

# Exp K: True all-eager (0 cached experts) reference across all 8 I2/J2/J3 streams + changing-context/KV-refresh equivalence audit
python scripts/expK_true_all_eager_verify.py
```

*(Note: Large binary `*_experts.npz` caches are excluded from the lightweight repository tarball to keep artifact download size small, and are regenerated locally whenever `expA_unified_benchmark.py` runs.)*

## Provenance & Environment Switching
- **TabICLv2**: `tabicl-classifier-v2-20260212.ckpt` (`n_estimators=4`)
  - *Exp A–G environment*: initial Colab L4 freeze in [`docs/colab_env_versions.txt`](docs/colab_env_versions.txt) (`tabicl==2.2.1` recorded on 2 Exp A logs; `unknown` in earlier Exp A–G and TabDPT JSONs). Historical `col_embed_ms`/`row_interact_ms`/`icl_pred_ms` in `expC_part1_micro.json` are uninstrumented (aggregate `fit`/`predict` and Exp I1 `torch.profiler`/`cProfile` are used instead).
  - *Exp H–K environment*: pinned `pip install tabicl==2.0.3` for `kv_cache`, profiler, weight-reuse, and Exp K true all-eager (`0 cached experts`) verification. Historical `eager_R1` fields in `expI`/`expJ` JSONs retained `FullGrowing` cached at `R=1` and are superseded by `results/expK/expK_true_all_eager_and_equiv.json` in Figure 4(c) and the manuscript.
- **TabICLv1.1**: `tabicl-classifier-v1.1-20250506.ckpt` (`n_estimators=4`)
- **TabDPT**: `tabdpt1_3.safetensors` (`context_size=min(N, 4096)`; package version unlogged in Exp D JSON)
- **Hardware**: Intel Xeon @ 2.20 GHz (12 vCPUs, 52.96 GiB RAM), NVIDIA L4 (24 GiB VRAM, driver 580.82.07, CUDA 13.0, PyTorch 2.14.1+cu130).
