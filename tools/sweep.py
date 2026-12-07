#!/usr/bin/env python3
"""The two grids behind the adaptation study, and the driver that runs them.

Every configuration is trained on all three partitions with three seeds, so the
grid is 12 configurations x 3 partitions x 3 seeds = 108 runs. The two grids
share one anchor — rank 4, alpha 8, query and value projections — which is the
model the paper reports. Sharing the anchor is what makes the two grids
comparable instead of merely adjacent.

    rank     the rank/alpha pair with the scaling factor held where it can be
             held: r2/a4, r4/a8, r8/a16, r16/a32 keep alpha/r = 2, and r4/a4,
             r4/a16, r4/a32 move the factor at fixed rank. Seven configurations.

    module   where the update is placed at fixed rank 4, alpha 8: query only,
             value only, the pair, all four attention projections, the channel
             MLP, and every linear layer. Six configurations.

Two of the module placements are parameter-matched on purpose. Query+value at
rank 4 is 409,600 parameters and so is fc1+fc2 at rank 4, because the attention
and MLP blocks of this backbone are both 1280 wide. A difference between them is
therefore a difference in placement, not in capacity.

Usage
-----
    python tools/sweep.py --grid all --data-root data --runs runs --dry-run
    python tools/sweep.py --grid rank --data-root data --runs runs
    python tools/sweep.py --grid module --runs runs --python python

Each cell is one subprocess call to `train_lora.py`. A cell whose
`run_summary.json` already exists is skipped, so an interrupted grid resumes
where it stopped. `--dry-run` prints the plan and touches nothing.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PARTITIONS = ("temporal_forward", "station_safe", "network_safe")
SEEDS = (20260921, 20260922, 20260923)

QV = "q_proj,v_proj"
QKVO = "q_proj,k_proj,v_proj,o_proj"
FFN = "fc1,fc2"
ALL = "all-linear"

# Short name per module specification. It is what a run directory is called.
SLUG = {QV: "qv", "q_proj": "q", "v_proj": "v", QKVO: "qkvo", FFN: "ffn", ALL: "all"}

# Sum of (fan_in + fan_out) over the adapted projections. Trainable parameters
# are rank x this value, so the count is fixed by the architecture and the grid
# can assert it before spending a GPU hour.
SUM_DD = {
    "q_proj": 51_200,
    "v_proj": 51_200,
    QV: 102_400,
    QKVO: 204_800,
    FFN: 102_400,
    ALL: 345_728,
}
MODULE_COUNT = {"q_proj": 20, "v_proj": 20, QV: 40, QKVO: 80, FFN: 40, ALL: 129}

RANK_SWEEP = (
    (2, 4, QV), (4, 8, QV), (8, 16, QV), (16, 32, QV),   # alpha/r held at 2
    (4, 4, QV), (4, 16, QV), (4, 32, QV),                # alpha/r at 1, 4, 8
)
MODULE_SWEEP = (
    (4, 8, "q_proj"), (4, 8, "v_proj"), (4, 8, QV),
    (4, 8, QKVO), (4, 8, FFN), (4, 8, ALL),
)


def label(rank: int, alpha: int, modules: str) -> str:
    return f"r{rank}a{alpha}-{SLUG[modules]}"


def cells(grid: str) -> list[tuple[int, int, str]]:
    """The unique configurations of a grid, in declaration order."""
    chosen = {"rank": RANK_SWEEP, "module": MODULE_SWEEP, "all": RANK_SWEEP + MODULE_SWEEP}[grid]
    seen, ordered = set(), []
    for entry in chosen:
        if entry not in seen:
            seen.add(entry)
            ordered.append(entry)
    return ordered


def run_dir(runs: Path, split: str, rank: int, alpha: int, modules: str, seed: int) -> Path:
    return runs / split / label(rank, alpha, modules) / f"s{seed}"


def plan(grid: str, data_root: Path, runs: Path) -> list[dict]:
    """Every (configuration, partition, seed) cell with its resolved paths."""
    out = []
    for rank, alpha, modules in cells(grid):
        for split in PARTITIONS:
            for seed in SEEDS:
                out.append({
                    "rank": rank,
                    "alpha": alpha,
                    "modules": modules,
                    "split": split,
                    "seed": seed,
                    "data": data_root / split,
                    "out": run_dir(runs, split, rank, alpha, modules, seed),
                    "expect_modules": MODULE_COUNT[modules],
                    "expect_trainable": rank * SUM_DD[modules],
                })
    return out


def command(cell: dict, python: str) -> list[str]:
    return [
        python, str(Path(__file__).with_name("train_lora.py")),
        "--data", str(cell["data"]),
        "--split", cell["split"],
        "--seed", str(cell["seed"]),
        "--rank", str(cell["rank"]),
        "--alpha", str(cell["alpha"]),
        "--target-modules", cell["modules"],
        "--expect-modules", str(cell["expect_modules"]),
        "--expect-trainable", str(cell["expect_trainable"]),
        "--out", str(cell["out"]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--grid", choices=("rank", "module", "all"), default="all")
    parser.add_argument("--data-root", type=Path, default=Path("data"),
                        help="directory holding one subdirectory per partition")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--python", default=sys.executable, help="interpreter for the subprocess")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    parser.add_argument("--keep-going", action="store_true",
                        help="continue after a failed cell instead of stopping")
    args = parser.parse_args()

    todo = plan(args.grid, args.data_root, args.runs)
    configurations = cells(args.grid)
    print(f"grid={args.grid}: {len(configurations)} configurations, "
          f"{len(todo)} cells ({len(PARTITIONS)} partitions x {len(SEEDS)} seeds)")

    failed, skipped, done = [], 0, 0
    for index, cell in enumerate(todo, start=1):
        summary = cell["out"] / "run_summary.json"
        if summary.is_file():
            skipped += 1
            continue
        argv = command(cell, args.python)
        if args.dry_run:
            print(f"[{index}/{len(todo)}] {' '.join(argv)}")
            continue
        print(f"[{index}/{len(todo)}] {cell['split']} "
              f"{label(cell['rank'], cell['alpha'], cell['modules'])} s{cell['seed']}",
              flush=True)
        result = subprocess.run(argv, check=False)
        if result.returncode != 0:
            failed.append(cell)
            print(f"  failed with exit code {result.returncode}", file=sys.stderr)
            if not args.keep_going:
                break
        else:
            done += 1

    if args.dry_run:
        return
    print(f"finished {done}, skipped {skipped} already complete, failed {len(failed)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
