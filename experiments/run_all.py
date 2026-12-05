"""Run every experiment for both tumours and write raw results to results/.

Usage (from the repo root):  python experiments/run_all.py
Deterministic: SQP starts use seed 0, GA runs use seeds 0-9.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import model                      # noqa: E402
from src.params import CASES, N            # noqa: E402
from src.sqp import make_starts, run_sqp   # noqa: E402
from src.ga import run_ga                  # noqa: E402

GA_SEEDS = range(10)
GA_GENERATIONS = 300
GA_GAP_LIMIT = 0.5   # spec 6.4: stop and report if best GA is this far above SQP


def main():
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    t_start = time.perf_counter()

    for case in CASES:
        # ---- Method 1: SQP from 5 starts
        sqp_runs = [run_sqp(case, d0, name) for name, d0 in make_starts().items()]
        best = min(sqp_runs, key=lambda r: r["Y"])
        d_best = np.array(best["d"])
        for r in sqp_runs:
            r["max_dd_to_best"] = float(np.max(np.abs(np.array(r["d"]) - d_best)))
        print(f"[{case.name}] SQP best Y = {best['Y']:.5f}")

        # ---- Method 2: GA over 10 seeds
        ga_runs = []
        for seed in GA_SEEDS:
            r = run_ga(case, seed, GA_GENERATIONS)
            r["max_dd_to_sqp"] = float(np.max(np.abs(np.array(r["d"]) - d_best)))
            r["gap_Y"] = r["Y"] - best["Y"]
            r["rel_gap_Y"] = r["gap_Y"] / abs(best["Y"])
            ga_runs.append(r)
            print(f"[{case.name}] GA seed {seed}: Y = {r['Y']:.5f}  gap = {r['gap_Y']:.2e}  "
                  f"({r['time_s']:.1f} s)")

        best_gap = min(r["gap_Y"] for r in ga_runs)
        if best_gap > GA_GAP_LIMIT:
            print(f"WARNING [{case.name}]: best GA gap {best_gap:.3f} > {GA_GAP_LIMIT}. "
                  "Spec 6.4 says stop and check with the team before changing anything.")

        std = np.full(N, 2.0)
        summary = {
            "case": case.name,
            "standard": {"d": std.tolist(), "Y": float(model.Y(std, case)),
                         "oar_bed": float(model.oar_bed(std)), "min_d": 2.0},
            "sqp": sqp_runs,
            "ga": ga_runs,
        }
        (out_dir / f"{case.name}.json").write_text(json.dumps(summary, indent=1))

    print(f"Done in {time.perf_counter() - t_start:.1f} s. Results in {out_dir}")


if __name__ == "__main__":
    main()
