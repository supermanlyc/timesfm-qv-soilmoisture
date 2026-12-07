#!/usr/bin/env python3
"""The three train/validation/test partition protocols.

The paper reports every result under all three. They differ only in the grouping
key that decides which side of a boundary a series falls on, so the leakage
control gets stricter from left to right:

    temporal_forward   global calendar cutoffs; nothing crosses a date
    station_safe       station-level grouping; a station never spans partitions
    network_safe       network-level grouping; a network never spans partitions

`temporal_forward` needs no assignment table: the cutoffs alone decide.
`station_safe` and `network_safe` need the frozen maps produced when the split was
built, because the assignment is a seeded draw and the maps are what pin it down.
Both maps ship in the data record under `splits/maps/`, so a reader reproduces the
partition exactly instead of re-drawing it.

Usage
-----
    python tools/splits.py --maps ../timesfm-qv-soilmoisture-data/splits/maps --summary
    python tools/splits.py --maps ... --protocol station_safe \
        --check validation_origins.csv.gz test_origins.csv.gz

`--summary` prints the partition sizes.

`--check` re-derives the partition of every row and applies three further tests:
each manifest must derive to exactly one partition, no origin may appear in two
manifests, and for `temporal_forward` the 512-step history and the 24-step target
must both stay inside the interval of the partition the origin falls in. It exits
non-zero if any test fails. Pass the manifests together — one manifest alone cannot
be tested for overlap.

What the counters must read, per protocol:

    station_safe   station 0, series 0, network non-zero (that is why network_safe exists)
    network_safe   0 for all three

For `station_safe` and `network_safe` the station and series counters are zero by
construction: the assignment table is a lookup, so the rule cannot put a station in
two partitions. They are reported because a reader should see them, not because they
can fail. What can fail is a manifest disagreeing with the map or with the other
manifest, and that is what the three tests above are for.

`temporal_forward` guarantees that the forecast origin sits on one side of a cutoff.
It does not claim the windows are disjoint: an origin just after a cutoff has a
history that reaches back before it, which is what a forward split means. The window
test checks the interval of the partition the origin belongs to — the stronger
property the paper states, and the one a boundary bug would break.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROTOCOLS = ("temporal_forward", "station_safe", "network_safe")
PARTITIONS = ("train", "validation", "test")

# Global calendar boundaries for temporal_forward. Every series is cut at the same
# three instants, so no series can straddle a boundary.
TEMPORAL_CUTOFFS = {
    "train": datetime(2004, 6, 4, tzinfo=timezone.utc),
    "validation": datetime(2015, 7, 26, tzinfo=timezone.utc),
    "test": datetime(2026, 9, 15, tzinfo=timezone.utc),
}

# Half-open interval a window must sit inside: [low, high). The paper's construction
# rule is that the history window and the forecast target both stay inside the
# partition, not just the origin, so the bounds are what the check below tests.
TEMPORAL_BOUNDS = {
    "train": (None, TEMPORAL_CUTOFFS["train"]),
    "validation": (TEMPORAL_CUTOFFS["train"], TEMPORAL_CUTOFFS["validation"]),
    "test": (TEMPORAL_CUTOFFS["validation"], TEMPORAL_CUTOFFS["test"]),
}

# Seed recorded with the frozen maps. It is not needed to reproduce the partition
# when the maps are present; it is here because it is what produced them.
ASSIGNMENT_SEED = 20260916


def load_map(path: Path, key_column: str) -> dict[str, str]:
    """Read one frozen assignment table: key -> partition."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != [key_column, "partition"]:
            raise SystemExit(f"{path}: expected header [{key_column}, partition], got {reader.fieldnames}")
        table = {}
        for row in reader:
            partition = row["partition"]
            if partition not in PARTITIONS:
                raise SystemExit(f"{path}: unknown partition {partition!r}")
            table[row[key_column]] = partition
    if not table:
        raise SystemExit(f"{path}: empty assignment table")
    return table


def load_maps(maps_dir: Path) -> dict[str, dict[str, str] | None]:
    """Load both assignment tables, if the directory has them."""
    station = maps_dir / "station_assignment.csv"
    network = maps_dir / "network_assignment.csv"
    return {
        "station_safe": load_map(station, "station_key") if station.is_file() else None,
        "network_safe": load_map(network, "network") if network.is_file() else None,
    }


def parse_timestamp(value: str) -> datetime:
    text = value.strip().replace(" ", "T")
    stamp = datetime.fromisoformat(text)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def partition_of(
    protocol: str,
    timestamp: str,
    *,
    station_key: str | None = None,
    network: str | None = None,
    maps: dict[str, dict[str, str] | None] | None = None,
) -> str:
    """Return the partition a single forecast origin belongs to."""
    if protocol == "temporal_forward":
        stamp = parse_timestamp(timestamp)
        if stamp <= TEMPORAL_CUTOFFS["train"]:
            return "train"
        if stamp <= TEMPORAL_CUTOFFS["validation"]:
            return "validation"
        return "test"

    if protocol not in ("station_safe", "network_safe"):
        raise SystemExit(f"unknown protocol {protocol!r}")
    if maps is None or maps.get(protocol) is None:
        raise SystemExit(f"protocol {protocol!r} needs its assignment map; pass --maps")

    table = maps[protocol]
    key = station_key if protocol == "station_safe" else network
    if key is None:
        raise SystemExit(f"protocol {protocol!r} needs the {protocol.split('_')[0]} key")
    if key not in table:
        raise SystemExit(f"{key!r} is not in the frozen {protocol} assignment map")
    return table[key]


def window_violations(row: dict[str, str], partition: str) -> list[str]:
    """Reasons a row's window leaves the interval of the partition it derives to.

    `partition_of` looks at the forecast origin only. That is the definition of the
    assignment, but it is not the whole construction rule: a window is admissible
    only if its 512-step history and its 24-step target also stay inside the
    partition. A row whose origin is inside and whose history reaches back across a
    cutoff would pass the origin test and still cross the boundary, so both ends are
    checked here. Manifests that carry only an origin timestamp return no reasons.
    """
    reasons: list[str] = []
    low, high = TEMPORAL_BOUNDS[partition]
    origin = parse_timestamp(timestamp_of(row))

    context = row.get("context_start_timestamp")
    target = row.get("target_end_timestamp")

    if context:
        start = parse_timestamp(context)
        if start >= origin:
            reasons.append("context_start_not_before_origin")
        elif low is not None and start < low:
            reasons.append("context_start_before_partition")

    if target:
        end = parse_timestamp(target)
        if end <= origin:
            reasons.append("target_end_not_after_origin")
        elif end > high:
            reasons.append("target_end_after_partition")

    return reasons


def overlap_counters(rows: list[dict[str, str]], protocol: str) -> dict[str, int]:
    """Count entities that appear in more than one partition.

    A non-zero counter is a leak *only* for the entity the protocol claims to hold
    disjoint. `station_safe` promises stations, series and groups; it does not
    promise networks, and its network counter is expected to be non-zero.
    """
    seen: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for field in ("network", "station", "series_id"):
            seen[field].add(f"{row[field]}\x00{row['_partition']}")
    counters = {}
    for field in ("network", "station", "series_id"):
        entities = defaultdict(set)
        for item in seen[field]:
            entity, _, partition = item.partition("\x00")
            entities[entity].add(partition)
        counters[field] = sum(1 for parts in entities.values() if len(parts) > 1)
    return counters


def read_origins(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# Origin manifests name the forecast instant differently across producers.
TIMESTAMP_COLUMNS = ("forecast_origin_timestamp", "origin_timestamp", "origin_ts", "timestamp")


def timestamp_of(row: dict[str, str]) -> str:
    for column in TIMESTAMP_COLUMNS:
        if row.get(column):
            return row[column]
    raise SystemExit(f"no timestamp column among {TIMESTAMP_COLUMNS} in {sorted(row)[:8]}")


def scope_to_protocol(rows: list[dict[str, str]], protocol: str) -> list[dict[str, str]]:
    """Restrict a pooled manifest to one protocol.

    The validation and test manifests pool all three protocols and carry the
    protocol name in `split`. Re-deriving a partition for a row that belongs to a
    different protocol would be comparing two different questions, so the pool is
    filtered first. A per-protocol manifest has no `split` column and is used as is.
    """
    if not rows or "split" not in rows[0]:
        return rows
    values = {row["split"] for row in rows}
    if protocol not in values:
        return rows
    return [row for row in rows if row["split"] == protocol]


def summarise(maps: dict[str, dict[str, str] | None]) -> dict:
    out = {}
    for protocol in PROTOCOLS:
        if protocol == "temporal_forward":
            out[protocol] = {
                "grouping_key": "global calendar cutoff",
                "cutoffs": {k: v.date().isoformat() for k, v in TEMPORAL_CUTOFFS.items()},
            }
            continue
        table = maps.get(protocol)
        if table is None:
            out[protocol] = {"error": "assignment map not found"}
            continue
        counts = Counter(table.values())
        out[protocol] = {
            "grouping_key": protocol.split("_")[0],
            "groups_per_partition": {p: counts.get(p, 0) for p in PARTITIONS},
            "seed": ASSIGNMENT_SEED,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", type=Path, help="directory holding the frozen assignment tables")
    parser.add_argument("--summary", action="store_true", help="print partition sizes")
    parser.add_argument("--check", type=Path, nargs="+", metavar="MANIFEST",
                        help="origin manifest(s) to re-derive; pass the training schedule, "
                             "validation and test manifests together to get the overlap counters")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="station_safe")
    args = parser.parse_args()

    maps = load_maps(args.maps) if args.maps else {"station_safe": None, "network_safe": None}

    if args.summary:
        import json

        print(json.dumps(summarise(maps), indent=2, sort_keys=True))

    if args.check:
        files: list[tuple[Path, list[dict[str, str]]]] = []
        for path in args.check:
            scoped = scope_to_protocol(read_origins(path), args.protocol)
            if not scoped:
                raise SystemExit(f"{path.name}: no {args.protocol} rows")
            print(f"{path.name}: {len(scoped)} {args.protocol} origins")
            files.append((path, scoped))

        declared_column = "partition" in files[0][1][0]
        rows: list[dict[str, str]] = []
        origin_file: dict[tuple[str, str], str] = {}
        problems = 0

        def report(message: str) -> None:
            nonlocal problems
            problems += 1
            if problems <= 5:
                print(message, file=sys.stderr)

        for path, scoped in files:
            per_file: Counter = Counter()
            for row in scoped:
                expected = partition_of(
                    args.protocol,
                    timestamp_of(row),
                    station_key=row.get("station"),
                    network=row.get("network"),
                    maps=maps,
                )
                row["_partition"] = expected
                per_file[expected] += 1

                if declared_column and row["partition"] != expected:
                    report(f"declared-partition mismatch: {row.get('station')} "
                           f"{timestamp_of(row)} declared={row['partition']} rule={expected}")

                if args.protocol == "temporal_forward":
                    for reason in window_violations(row, expected):
                        report(f"window violation: {row.get('station')} "
                               f"{timestamp_of(row)} {reason}")

                key = (row.get("series_id", ""), timestamp_of(row))
                previous = origin_file.setdefault(key, path.name)
                if previous != path.name:
                    report(f"origin in two manifests: {row.get('station')} "
                           f"{timestamp_of(row)} in {previous} and {path.name}")

                rows.append(row)

            if len(per_file) > 1:
                report(f"{path.name}: derives to {len(per_file)} partitions {dict(per_file)}; "
                       f"a manifest should hold exactly one")
            else:
                only = next(iter(per_file))
                print(f"  -> all {per_file[only]} derive to {only}")

        counts = Counter(row["_partition"] for row in rows)
        print(f"{args.protocol}: {len(rows)} origins -> "
              + ", ".join(f"{p} {counts.get(p, 0)}" for p in PARTITIONS))
        if declared_column:
            print("declared partitions: every row checked against the rule")
        else:
            print("declared partitions: no `partition` column, so each manifest is "
                  "required to derive to a single partition instead")
        print("overlap counters:", overlap_counters(rows, args.protocol))
        print(f"problems: {problems}")
        if problems:
            raise SystemExit(1)

    if not args.summary and not args.check:
        parser.print_help()


if __name__ == "__main__":
    main()
