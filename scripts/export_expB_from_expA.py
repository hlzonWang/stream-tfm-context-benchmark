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
    # Merge per-stream JSONs deterministically in sorted stream-name order
    indiv = sorted(
        p for p in expa_dir.glob("*.json")
        if p.name != "expA_all_22_streams.json"
    )
    if not indiv:
        raise FileNotFoundError(f"No per-stream JSON files found in {expa_dir}")

    rows = [json.loads(p.read_text()) for p in indiv]
    names = [r["name"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate stream names found: {names}")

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
