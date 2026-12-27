#!/usr/bin/env python3
"""
Export standalone `results/expB/expB_aggregation_matrix.json` directly from
merged `results/expA/expA_all_22_streams.json` (which contains identical inline
30-aggregator `expB_replay` outputs computed over the exact 9 base expert forecasts).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES_ROOT = Path(os.environ.get("VLDB_EAB_RESULTS_DIR", str(ROOT / "results")))


def main():
    expa_dir = RES_ROOT / "expA"
    # Merge per-stream JSONs deterministically; if both shipped <Stream>.json and
    # fingerprinted <Stream>_<hash>.json exist, keep the newest file per stream name.
    indiv = sorted(
        p for p in expa_dir.glob("*.json")
        if p.name != "expA_all_22_streams.json"
    )
    if not indiv:
        raise FileNotFoundError(f"No per-stream JSON files found in {expa_dir}")

    by_name = {}
    dup_count = 0
    for p in indiv:
        rec = json.loads(p.read_text())
        nm = rec["name"]
        mtime = p.stat().st_mtime
        if nm in by_name:
            dup_count += 1
            if mtime >= by_name[nm][0]:
                by_name[nm] = (mtime, p.name, rec)
        else:
            by_name[nm] = (mtime, p.name, rec)
    if dup_count > 0:
        print(
            f"[INFO] Deduplicated {dup_count} extra per-stream JSON file(s) by newest mtime "
            f"(set VLDB_EAB_RESULTS_DIR to an empty directory for clean from-scratch reruns).",
            flush=True,
        )
    rows = [by_name[nm][2] for nm in sorted(by_name.keys())]

    expected_22 = {
        "Airlines", "Bank_Marketing", "ClickPred_KDD12", "Covertype",
        "EEG_Eye_State", "Electricity", "Elevators_IID", "GasSensor_Drift",
        "GesturePhase", "House16H_IID", "Insects_abrupt", "Insects_abrupt_imb",
        "Insects_gradual", "Insects_incremental", "Insects_incremental_abrupt",
        "Insects_incremental_reoccurring", "Magic_IID", "NOAA_Weather",
        "Nomao", "Phishing", "Phoneme_IID", "Rialto",
    }
    found = set(by_name.keys())
    if found != expected_22:
        raise ValueError(
            f"Stream manifest mismatch: missing={sorted(expected_22 - found)}, "
            f"unexpected={sorted(found - expected_22)}"
        )
    protocols = {r.get("config", {}).get("protocol_version") for r in rows}
    if len(protocols) > 1:
        raise ValueError(f"Mixed Exp A protocol versions detected: {sorted(str(p) for p in protocols)}")

    merged_path = expa_dir / "expA_all_22_streams.json"
    merged_path.write_text(json.dumps(rows, indent=2))

    b_streams = []
    for r in rows:
        if "expB_replay" not in r:
            raise KeyError(f"Stream {r['name']} missing inline expB_replay")
        b_streams.append({
            "name": r["name"],
            "group": r["group"],
            "family": r["family"],
            "is_iid": r["is_iid"],
            "n_steps": r["n_steps"],
            "diversity": r["diversity"],
            "aggregators": r["expB_replay"],
        })

    out_b = RES_ROOT / "expB" / "expB_aggregation_matrix.json"
    out_b.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "exported_from_expA_inline_replay",
        "n_streams": len(b_streams),
        "streams": b_streams,
    }
    out_b.write_text(json.dumps(payload, indent=2))
    print(f"Merged {len(rows)} streams -> {merged_path} and exported -> {out_b}", flush=True)


if __name__ == "__main__":
    main()
