"""
Instrumented GPU Tabular Foundation Model & Streaming Baseline Wrappers
for PVLDB Vol. 20 EA&B Evaluation.

Provides:
  - Exact CUDA-synchronized stage timing (fit_s, predict_s) and peak GPU VRAM (MB)
  - Explicit checkpoint & dependency provenance metadata
  - Explicit logging of single-class fallback events and effective context sizes
  - Fair, strong tabular/streaming baselines: LightGBM, CatBoost, River ARF
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

warnings.filterwarnings("ignore")


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def get_peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _pkg_ver(name: str) -> str:
    try:
        import importlib.metadata as im
        return im.version(name)
    except Exception:
        return "unknown"


def build_tfm_classifier(backbone: str, n_estimators: int = 4, device: str = "cuda"):
    """
    Construct a reusable GPU TFM classifier and return (instance, provenance_dict).
    Supported:
      - 'tabiclv2'   : default TabICLClassifier (TabICLv2 checkpoint)
      - 'tabiclv1_1' : TabICLClassifier(checkpoint_version='tabicl-classifier-v1.1-20250506.ckpt')
      - 'tabdpt'     : TabDPTClassifier
    """
    prov: Dict[str, Any] = {"backbone": backbone, "device": device}
    if backbone == "tabiclv2":
        from tabicl import TabICLClassifier
        clf = TabICLClassifier(device=device, n_estimators=n_estimators, verbose=False)
        prov["n_estimators"] = n_estimators
        prov["package_version"] = _pkg_ver("tabicl")
        prov["checkpoint_version"] = getattr(clf, "checkpoint_version", "default_v2")
        return clf, prov
    elif backbone == "tabiclv1_1":
        from tabicl import TabICLClassifier
        ckpt = "tabicl-classifier-v1.1-20250506.ckpt"
        clf = TabICLClassifier(device=device, n_estimators=n_estimators, checkpoint_version=ckpt, verbose=False)
        prov["n_estimators"] = n_estimators
        prov["package_version"] = _pkg_ver("tabicl")
        prov["checkpoint_version"] = ckpt
        return clf, prov
    elif backbone == "tabdpt":
        from tabdpt import TabDPTClassifier
        clf = TabDPTClassifier(device=device)
        prov["package_version"] = _pkg_ver("tabdpt")
        prov["model_path"] = str(getattr(clf, "path", "unknown"))
        prov["context_reduction"] = str(getattr(clf, "context_reduction", "unknown"))
        return clf, prov
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")


def build_tfm_regressor(n_estimators: int = 4, device: str = "cuda"):
    import tabicl
    from tabicl import TabICLRegressor
    reg = TabICLRegressor(device=device, n_estimators=n_estimators, verbose=False)
    prov = {
        "backbone": "tabicl_reg",
        "package_version": getattr(tabicl, "__version__", "unknown"),
        "n_estimators": n_estimators,
        "device": device,
    }
    return reg, prov


def single_class_fallback_probs(
    n_eval: int,
    n_classes: int,
    class_id: int,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Shared deterministic single-class fallback probability matrix using a uniform
    smoothing epsilon (`eps=1e-5`) across all TFM/GBDT and cached/eager branches.
    """
    if n_eval < 0:
        raise ValueError(f"Invalid n_eval={n_eval}")
    if n_classes < 2:
        raise ValueError(f"Invalid n_classes={n_classes}; expected >= 2")
    cid = int(class_id)
    if cid < 0 or cid >= n_classes:
        raise ValueError(f"Fallback class_id={cid} out of range [0, {n_classes})")
    if not (0.0 < eps < 1.0 / n_classes):
        raise ValueError(f"Invalid smoothing eps={eps} for n_classes={n_classes}")
    out = np.full((n_eval, n_classes), eps, dtype=np.float64)
    out[:, cid] = 1.0 - eps * (n_classes - 1)
    return out


def align_and_smooth_probs(
    raw: np.ndarray,
    classes_: Any,
    n_classes: int,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Strictly validate and align estimator probabilities onto [0, n_classes) with
    uniform smoothing (`eps=1e-5`). Rejects non-finite probabilities, mismatched
    shapes, and negative/out-of-range/duplicate class IDs.
    """
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability array, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values in raw predicted probabilities")
    cls = np.asarray(list(classes_), dtype=np.int64)
    if cls.ndim != 1 or len(cls) != arr.shape[1]:
        raise ValueError(f"classes_ length {len(cls)} does not match raw shape {arr.shape}")
    if np.any(cls < 0) or np.any(cls >= n_classes):
        raise ValueError(f"Out-of-range class IDs in classes_={cls.tolist()} for n_classes={n_classes}")
    if len(np.unique(cls)) != len(cls):
        raise ValueError(f"Duplicate class IDs in classes_={cls.tolist()}")

    out = np.full((arr.shape[0], n_classes), eps, dtype=np.float64)
    for col_i, c in enumerate(cls):
        out[:, int(c)] = arr[:, col_i]
    out /= (out.sum(axis=1, keepdims=True) + 1e-12)
    out = np.clip(out, eps, 1.0 - eps)
    out /= (out.sum(axis=1, keepdims=True) + 1e-12)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values after probability normalization")
    return out


def timed_tfm_predict_proba(
    tfm_instance: Any,
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_eval: np.ndarray,
    n_classes: int,
    backbone: str = "tabiclv2",
    tabdpt_context_size: Optional[int] = None,
    sync_cuda: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Run a single TFM context evaluation with exact stage-by-stage timing.
    Returns (probs[N_eval, n_classes], timing_dict).
    """
    if len(y_ctx) == 0:
        raise ValueError("Empty context passed to timed_tfm_predict_proba.")
    present = np.unique(y_ctx)
    if len(present) < 2:
        out = single_class_fallback_probs(len(X_eval), n_classes, int(present[0]), eps=1e-5)
        return out, {
            "fit_s": 0.0,
            "predict_s": 0.0,
            "total_s": 0.0,
            "ctx_rows": int(len(y_ctx)),
            "single_class_fallback": 1,
        }

    if sync_cuda:
        _cuda_sync()
    t0 = time.perf_counter()
    tfm_instance.fit(X_ctx, y_ctx)
    if sync_cuda:
        _cuda_sync()
    t1 = time.perf_counter()

    if backbone == "tabdpt":
        eff_ctx = int(len(y_ctx)) if tabdpt_context_size is None else min(int(len(y_ctx)), int(tabdpt_context_size))
        raw = tfm_instance.predict_proba(X_eval, context_size=eff_ctx)
    else:
        raw = tfm_instance.predict_proba(X_eval)

    if sync_cuda:
        _cuda_sync()
    t2 = time.perf_counter()

    classes_ = getattr(tfm_instance, "classes_", present)
    out = align_and_smooth_probs(raw, classes_, n_classes, eps=1e-5)

    return out, {
        "fit_s": float(t1 - t0),
        "predict_s": float(t2 - t1),
        "total_s": float(t2 - t0),
        "ctx_rows": int(len(y_ctx)),
        "single_class_fallback": 0,
    }


def timed_tfm_predict_reg(
    tfm_reg: Any,
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_eval: np.ndarray,
    sync_cuda: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if len(y_ctx) < 4 or float(np.std(y_ctx)) < 1e-8:
        pred = np.full(len(X_eval), float(np.mean(y_ctx)), dtype=np.float64)
        return pred, {"fit_s": 0.0, "predict_s": 0.0, "total_s": 0.0, "ctx_rows": int(len(y_ctx))}
    if sync_cuda:
        _cuda_sync()
    t0 = time.perf_counter()
    tfm_reg.fit(X_ctx, y_ctx)
    if sync_cuda:
        _cuda_sync()
    t1 = time.perf_counter()
    pred = np.asarray(tfm_reg.predict(X_eval), dtype=np.float64)
    if sync_cuda:
        _cuda_sync()
    t2 = time.perf_counter()
    return pred, {
        "fit_s": float(t1 - t0),
        "predict_s": float(t2 - t1),
        "total_s": float(t2 - t0),
        "ctx_rows": int(len(y_ctx)),
    }


def timed_lgbm_predict_proba(
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_eval: np.ndarray,
    n_classes: int,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    present = np.unique(y_ctx)
    if len(present) < 2:
        out = single_class_fallback_probs(len(X_eval), n_classes, int(present[0]), eps=1e-5)
        return out, {"fit_s": 0.0, "predict_s": 0.0, "total_s": 0.0, "ctx_rows": int(len(y_ctx))}
    import lightgbm as lgb
    t0 = time.perf_counter()
    clf = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.06, num_leaves=31,
        random_state=seed, verbose=-1, n_jobs=-1,
    )
    clf.fit(X_ctx, y_ctx)
    t1 = time.perf_counter()
    raw = clf.predict_proba(X_eval)
    t2 = time.perf_counter()
    out = align_and_smooth_probs(raw, clf.classes_, n_classes, eps=1e-5)
    return out, {"fit_s": float(t1 - t0), "predict_s": float(t2 - t1), "total_s": float(t2 - t0), "ctx_rows": int(len(y_ctx))}


def timed_catboost_predict_proba(
    X_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_eval: np.ndarray,
    n_classes: int,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    present = np.unique(y_ctx)
    if len(present) < 2:
        out = single_class_fallback_probs(len(X_eval), n_classes, int(present[0]), eps=1e-5)
        return out, {"fit_s": 0.0, "predict_s": 0.0, "total_s": 0.0, "ctx_rows": int(len(y_ctx))}
    from catboost import CatBoostClassifier
    t0 = time.perf_counter()
    clf = CatBoostClassifier(
        iterations=150, learning_rate=0.08, depth=6,
        random_seed=seed, verbose=0, allow_writing_files=False, thread_count=-1,
    )
    clf.fit(X_ctx, y_ctx)
    t1 = time.perf_counter()
    raw = clf.predict_proba(X_eval)
    t2 = time.perf_counter()
    out = align_and_smooth_probs(raw, clf.classes_, n_classes, eps=1e-5)
    return out, {"fit_s": float(t1 - t0), "predict_s": float(t2 - t1), "total_s": float(t2 - t0), "ctx_rows": int(len(y_ctx))}


def timed_lgbm_predict_reg(X_ctx: np.ndarray, y_ctx: np.ndarray, X_eval: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, Dict[str, float]]:
    import lightgbm as lgb
    t0 = time.perf_counter()
    reg = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.06, num_leaves=31, random_state=seed, verbose=-1, n_jobs=-1)
    reg.fit(X_ctx, y_ctx)
    t1 = time.perf_counter()
    pred = np.asarray(reg.predict(X_eval), dtype=np.float64)
    t2 = time.perf_counter()
    return pred, {"fit_s": float(t1 - t0), "predict_s": float(t2 - t1), "total_s": float(t2 - t0), "ctx_rows": int(len(y_ctx))}


def timed_catboost_predict_reg(X_ctx: np.ndarray, y_ctx: np.ndarray, X_eval: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, Dict[str, float]]:
    from catboost import CatBoostRegressor
    t0 = time.perf_counter()
    reg = CatBoostRegressor(iterations=150, learning_rate=0.08, depth=6, random_seed=seed, verbose=0, allow_writing_files=False, thread_count=-1)
    reg.fit(X_ctx, y_ctx)
    t1 = time.perf_counter()
    pred = np.asarray(reg.predict(X_eval), dtype=np.float64)
    t2 = time.perf_counter()
    return pred, {"fit_s": float(t1 - t0), "predict_s": float(t2 - t1), "total_s": float(t2 - t0), "ctx_rows": int(len(y_ctx))}


class RiverARFBaseline:
    """Official River Adaptive Random Forest with exact causal batch evaluation + timing."""

    def __init__(self, n_classes: int, n_models: int = 10, seed: int = 42):
        from river.forest import ARFClassifier
        self.n_classes = int(n_classes)
        self.arf = ARFClassifier(n_models=n_models, seed=seed)

    def warmup_fit(self, X0: np.ndarray, y0: np.ndarray) -> float:
        t0 = time.perf_counter()
        keys = [f"f{j}" for j in range(X0.shape[1])]
        for i in range(len(y0)):
            self.arf.learn_one(dict(zip(keys, X0[i].tolist())), int(y0[i]))
        return float(time.perf_counter() - t0)

    def predict_and_update(self, X_cur: np.ndarray, y_cur: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        keys = [f"f{j}" for j in range(X_cur.shape[1])]
        dicts = [dict(zip(keys, X_cur[i].tolist())) for i in range(len(y_cur))]
        t0 = time.perf_counter()
        probs = np.full((len(y_cur), self.n_classes), 1e-5, dtype=np.float64)
        for i, xi in enumerate(dicts):
            p_dict = self.arf.predict_proba_one(xi)
            if p_dict:
                for c, pv in p_dict.items():
                    if int(c) < self.n_classes:
                        probs[i, int(c)] = float(pv)
        probs /= (probs.sum(axis=1, keepdims=True) + 1e-12)
        probs = np.clip(probs, 1e-5, 1.0 - 1e-5)
        probs /= (probs.sum(axis=1, keepdims=True) + 1e-12)
        t1 = time.perf_counter()
        for xi, yi in zip(dicts, y_cur):
            self.arf.learn_one(xi, int(yi))
        t2 = time.perf_counter()
        return probs, {"predict_s": float(t1 - t0), "fit_s": float(t2 - t1), "total_s": float(t2 - t0)}
