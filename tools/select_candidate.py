#!/usr/bin/env python3
"""Turn a finished grid into the comparison the paper reports.

Selection happens on validation only. For one run, the checkpoint is chosen at
the milestone with the lowest macro MAE; ties within 1e-6 fall to the lower macro
RMSE, then to the earlier milestone. That rule lives in `train_lora.py` and is
applied while training, so a run directory already carries its selected
checkpoint. This script compares runs.

For one configuration the statistic is the mean over the nine runs (three
partitions x three seeds). Configurations are ordered by mean macro MAE, ties
broken by mean macro RMSE and then by the smaller adapter. The mean is
unweighted across partitions on purpose: the three partitions ask different
questions and none of them is the reference.

The spread is reported as the mean of the three within-partition seed standard
deviations, not as the deviation over all nine runs. Pooling would fold the
difference between partitions into the error bar and make every configuration
look equally uncertain.

The parameter-efficiency frontier is reported alongside the ordering. It exists
because the two orderings do not have to agree, and where they disagree the
cheaper adapter is the one to ship — an adapter that buys a few thousandths of
MAE for four times the parameters is not a better adapter.

Usage
-----
    python tools/select_candidate.py --runs runs
    python tools/select_candidate.py --runs runs --out selection.json --require-complete
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PARTITIONS = ("temporal_forward", "station_safe", "network_safe")
SEEDS = (20260921, 20260922, 20260923)
EXPECTED_RUNS = len(PARTITIONS) * len(SEEDS)
# A configuration is complete only when every (partition, seed) cell is present.
# Comparing the partition set and the seed set separately would accept nine runs
# with one cell duplicated and another missing.
EXPECTED_CELLS = frozenset((partition, seed) for partition in PARTITIONS for seed in SEEDS)


def load(runs: Path) -> list[dict]:
    """Every completed run under the tree, tagged with where it lives."""
    rows = []
    for path in sorted(runs.rglob("run_summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        best = payload.get("best") or {}
        if "macro_mae" not in best:
            print(f"skipping {path}: no selected checkpoint", file=sys.stderr)
            continue
        rows.append({
            "path": str(path.parent),
            "split": payload["split"],
            "seed": payload["seed"],
            "rank": payload["rank"],
            "alpha": payload["alpha"],
            "modules": tuple(payload["target_modules"]),
            "parameters": payload["trainable_parameters"],
            "mae": best["macro_mae"],
            "rmse": best["macro_rmse"],
        })
    return rows


def key_of(row: dict) -> tuple:
    return (row["rank"], row["alpha"], row["modules"])


def aggregate(rows: list[dict]) -> dict[tuple, dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[key_of(row)].append(row)

    stats = {}
    for key, group in grouped.items():
        mae = [r["mae"] for r in group]
        rmse = [r["rmse"] for r in group]
        per_split, seed_sd = {}, []
        for split in PARTITIONS:
            values = [r["mae"] for r in group if r["split"] == split]
            if not values:
                continue
            per_split[split] = {"mae": statistics.fmean(values), "runs": len(values)}
            if len(values) > 1:
                seed_sd.append(statistics.stdev(values))
        stats[key] = {
            "rank": key[0],
            "alpha": key[1],
            "scaling_alpha_over_r": key[1] / key[0],
            "target_modules": list(key[2]),
            "parameters": group[0]["parameters"],
            "runs": len(group),
            "complete": {(r["split"], r["seed"]) for r in group} == EXPECTED_CELLS,
            "mae_mean": statistics.fmean(mae),
            "mae_sd": statistics.fmean(seed_sd) if seed_sd else 0.0,
            "rmse_mean": statistics.fmean(rmse),
            "rmse_sd": statistics.stdev(rmse) if len(rmse) > 1 else 0.0,
            "per_split": per_split,
        }
    return stats


def ordered(stats: dict[tuple, dict]) -> list[tuple]:
    """Mean MAE, then mean RMSE, then the smaller adapter."""
    return sorted(stats, key=lambda k: (stats[k]["mae_mean"], stats[k]["rmse_mean"],
                                        stats[k]["parameters"]))


def frontier(stats: dict[tuple, dict]) -> list[tuple]:
    """Configurations no other configuration beats on both axes at once."""
    keep = []
    for key, entry in stats.items():
        dominated = any(
            other["mae_mean"] <= entry["mae_mean"]
            and other["parameters"] <= entry["parameters"]
            and (other["mae_mean"] < entry["mae_mean"]
                 or other["parameters"] < entry["parameters"])
            for other_key, other in stats.items() if other_key != key
        )
        if not dominated:
            keep.append(key)
    return sorted(keep, key=lambda k: stats[k]["parameters"])


def name_of(entry: dict) -> str:
    return f"r{entry['rank']}a{entry['alpha']}-{'+'.join(m.replace('_proj', '') for m in entry['target_modules'])}"


def report(stats: dict[tuple, dict], out: Path | None, require_complete: bool) -> None:
    if require_complete:
        short = [name_of(v) for v in stats.values() if not v["complete"]]
        if short:
            raise SystemExit(f"incomplete configurations: {', '.join(sorted(short))}")

    ranking = ordered(stats)
    print(f"{'configuration':<26}{'params':>10}{'MAE':>18}{'RMSE':>10}")
    for key in ranking:
        entry = stats[key]
        print(f"{name_of(entry):<26}{entry['parameters']:>10,}"
              f"{entry['mae_mean']:>12.4f} ± {entry['mae_sd']:.4f}"
              f"{entry['rmse_mean']:>10.4f}")

    print(f"\nmean macro MAE by partition (seed mean, same order)")
    header = "".join(f"{p:>18}" for p in PARTITIONS)
    print(f"{'configuration':<26}{header}")
    for key in ranking:
        entry = stats[key]
        cells = "".join(f"{entry['per_split'].get(p, {}).get('mae', float('nan')):>18.4f}"
                        for p in PARTITIONS)
        print(f"{name_of(entry):<26}{cells}")

    best = stats[ranking[0]]
    print(f"\nlowest mean macro MAE: {name_of(best)} at {best['mae_mean']:.4f} "
          f"({best['parameters']:,} parameters)")

    pareto = frontier(stats)
    print("\nparameter-efficiency frontier:")
    for key in pareto:
        entry = stats[key]
        print(f"  {name_of(entry):<26}{entry['parameters']:>10,}{entry['mae_mean']:>12.4f}")

    cheapest = min(stats.values(), key=lambda v: v["parameters"])
    print(f"\nsmallest adapter: {name_of(cheapest)} at {cheapest['parameters']:,} parameters, "
          f"mean macro MAE {cheapest['mae_mean']:.4f}")

    if out:
        payload = {
            "expected_runs_per_configuration": EXPECTED_RUNS,
            "ranking": [name_of(stats[k]) for k in ranking],
            "best_by_mean_macro_mae": name_of(best),
            "parameter_efficiency_frontier": [name_of(stats[k]) for k in pareto],
            "configurations": {name_of(stats[k]): stats[k] for k in ranking},
        }
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(out)
        print(f"\nwrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, help="write the full comparison as JSON")
    parser.add_argument("--require-complete", action="store_true",
                        help="refuse to rank unless every configuration has all nine runs")
    args = parser.parse_args()

    rows = load(args.runs)
    if not rows:
        raise SystemExit(f"no run_summary.json under {args.runs}")
    stats = aggregate(rows)
    print(f"{len(rows)} runs over {len(stats)} configurations\n")
    report(stats, args.out, args.require_complete)


if __name__ == "__main__":
    main()
