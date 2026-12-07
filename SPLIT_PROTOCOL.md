# Split protocol

This file states the train/validation/test partition rules in full. The manifests
themselves are in the companion data record; `tools/splits.py` applies the rules
below to any origin manifest and reports the overlap counters, so a reader can
check a rebuilt partition against this document without re-deriving it.

Everything below is a statement of what was frozen, not a description of intent.
Where a rule is a random assignment, the seed is given.

---

## 1. Source archive

| | |
|---|---|
| product | ISMN in-situ soil moisture, combined sensor depths |
| snapshot file | `Data_separate_files_header_19500101_20260915_13968_J5KW_20260915.zip` |
| SHA-256 | `E0E06D54A362125AF2F19C26BB26C5DB02CF83CA334656A62F042D6EA6D2DDCF` |
| bytes | 1,596,865,533 |
| requested range | 1950-01-01 through 2026-09-15 — the window asked for at download, encoded in the file name |
| observed span | 1952-06 through 2026-09 — the first and last record actually present |

The two ranges are not the same and the split uses the second: the calendar
percentiles behind `temporal_forward` are taken over the observed span, and the
forecast origins this study uses fall between 1996-02-27 and 2026-09-14.

A different copy of the archive produces different splits. The archive itself is
not redistributable; register at <https://ismn.earth>.

---

## 2. The three protocols

The paper reports every result under all three. They differ only in the grouping
key used to assign a series to a partition — the leakage control gets
progressively stricter from left to right.

| protocol | grouping key | what is guaranteed disjoint | what is *not* |
|---|---|---|---|
| `temporal_forward` | global calendar cutoffs | nothing is shared across the cut in time | the same station can appear on both sides of a cutoff |
| `station_safe` | `station_key` | station, series and group | the same **network** can span partitions |
| `network_safe` | `network` | network, station, series and group | — |

### 2.1 `temporal_forward` — global calendar cutoffs

One set of dates applies to every series, so no series can straddle a boundary.
No assignment table is needed: the cutoffs alone decide.

| partition | ends at |
|---|---|
| train | 2004-06-04 00:00:00 |
| validation | 2015-07-26 00:00:00 |
| test | 2026-09-15 00:00:00 |

Series with usable support: train 3,511 / validation 9,867 / test 11,757.

The cutoffs decide the partition of a forecast *origin*. A window is admissible only
if its 512-step history and its 24-step target also stay inside that same interval,
so an origin sitting just after a cutoff cannot pull in a target from the partition
before it. `tools/splits.py --protocol temporal_forward --check` tests this on the
evaluation manifests and names any row whose history starts before the interval or
whose target ends after it.

### 2.2 `station_safe` — station-level grouping

Group key `station_key`, assignment seed **20260916**. The resulting
station → partition table ships as `splits/maps/station_assignment.csv` (3,300
rows) in the data record.

| | train | validation | test |
|---|---:|---:|---:|
| stations | 2,311 | 491 | 498 |
| series | 12,790 | 2,788 | 2,733 |
| observations | 322,615,717 | 69,734,122 | 71,138,084 |

Overlap counters: station 0, series 0, group 0. **Network overlap is 74 of 89 by
design** — 74 networks have stations on more than one side of the boundary and so
contribute to both. This is the whole reason `network_safe` exists; the 74 is not a
leak under this protocol's stated guarantee.

The station and series counters are structural, not statistical: the assignment
table sends each station to exactly one partition, so the counters cannot be
anything but 0. `tools/splits.py --protocol station_safe --check` re-derives the
partition of every row in the evaluation manifests and confirms it, and applies
three further tests that can fail: each manifest must derive to exactly one
partition, no forecast origin may appear in two manifests, and every row's derived
partition must agree with the manifest's own label where one is given.

That check's network counter reads **44**, against **74** at map level, and the two
count different things. The map-level 74 counts networks whose stations fall on more
than one side of *any* of the three partitions; the manifest counter sees only the
validation and test manifests, so it counts networks present in both of those. A
network that straddles train and exactly one evaluation partition is in the 74 and
not in the 44, and so is a station that contributed no window. The map-level count
is the one that describes the split.

Both numbers are reproducible from the data record alone. `station_assignment.csv`
keys each station as `NETWORK::Station`, so the network of every row is in the key:
grouping the 3,300 rows by that prefix recovers 89 networks, and 74 of them hold
stations in more than one partition. The 44 needs the two origin manifests as well,
because it is a statement about which networks actually produced evaluation windows.

### 2.3 `network_safe` — network-level grouping

Group key `network`, same seed **20260916**. The resulting table ships as
`splits/maps/network_assignment.csv` (89 rows).

| | train | validation | test |
|---|---:|---:|---:|
| networks | 63 | 16 | 10 |
| series | 10,402 | 1,317 | 6,592 |
| observations | 281,819,600 | 24,279,021 | 157,389,302 |

All four overlap counters are 0: network, station, series, group.

---

## 3. Windows and sampling

| parameter | value |
|---|---|
| context length | 512 |
| horizon | 24 |
| batch size | 64 |
| training-schedule seed | `20260920` |
| run seeds | `20260921`, `20260922`, `20260923` |
| training schedule | 250,000 windows per protocol, drawn with replacement |
| milestones | 50,000 / 100,000 / 150,000 / 200,000 / 250,000 examples; a milestone fires on the first batch that reaches it, so the first three land at 50,048 / 100,032 / 150,016 and the last two land exactly |

Validation origins total **303,345**, split by protocol as
218,165 (`temporal_forward`) + 59,942 (`station_safe`) + 25,238 (`network_safe`).
Test origins total **505,870**.

A window is admissible only if the full 512-step context and the 24-step horizon
are both present at native sampling and pass the quality flag. No imputation, no
resampling, no forward fill: a gap breaks the window instead of being bridged.

---

## 4. Index files

These are the artefacts that make the partition checkable. They live in the
companion data record under `splits/`, not in this repository, because they carry
timestamps and station identifiers.

| file | rows | contents |
|---|---:|---|
| `splits/ismn/validation_origins.csv.gz` | 303,345 | validation origins, all three protocols |
| `splits/ismn/test_origins.csv.gz` | 505,870 | test origins, all three protocols |

The other index files are the two assignment tables listed at the end of this
section and the five NEON files listed in §6.

Every file carries `split / network / station / series_id / *_timestamp / ordinal`
only. **No soil-moisture value appears in any of them**, and none can be inverted
into an observed series.

The training schedule is drawn, not listed: 250,000 windows per protocol with
replacement from the admissible windows of that partition, under seed `20260920`.
The coverage it realises is in `README.md` in the data record.

The partition definitions are the two assignment tables plus the three cutoffs:

- `splits/maps/station_assignment.csv` — the full station → partition map
- `splits/maps/network_assignment.csv` — the full network → partition map
- §2.1 — the cutoffs for `temporal_forward`

Those maps are complete: with them, the assignment is reproduced exactly and needs
no random number generator at all. The seed is recorded because it is what
produced them.

---

## 5. What a reader can verify without the raw archive

Per-partition series-key digests were recorded when the split was frozen, so a
rebuilt split can be compared at the key level:

| protocol | train | validation | test |
|---|---|---|---|
| `station_safe` | `6cadeba5…54f0` | `82f3bb79…f449` | `3e04a8da…ee40` |
| `network_safe` | `b4f6cd0d…71be` | `fc1a562c…9ae1` | `b75daffd…deee` |

Plus the overlap counters in §2.2 and §2.3, which are the actual leakage test, and
the assignment tables in §4, which are the actual partition definition.

---

## 6. NEON external validation

The NEON partition is not a train/validation/test split. The adapters are trained on
ISMN and transferred unchanged, so every NEON window is an evaluation window and
NEON contributes no training data. This is direct transfer, not zero-shot: the
weights were adapted, just not on NEON. Zero-shot in this study means the frozen
backbone, which is never adapted at all. What is frozen for NEON is the window
construction.

| | |
|---|---|
| product | NEON DP1.00094.001, `VSWCMean` |
| grid | native UTC 30-minute `startDateTime`; no interpolation, fill or resample |
| quality rule | `VSWCFinalQF == 0` AND finite AND within the physical range [0, 1] |
| series | 77 across 8 sites |
| valid slots | 1,413,938 of 2,701,776 expected (52.3 %) |
| task A | context 48 → horizon 24, **150,134** origins over 73 series |
| task B | context 96 → horizon 48, **53,757** origins over 64 series |

Index files, in the data record under `splits/neon/`:

| file | contents |
|---|---|
| `origins_48_24.csv.gz` | task-A window origins |
| `origins_96_48.csv.gz` | task-B window origins |
| `series_index.csv` | series → site → depth mapping, with the per-series quality accounting |
| `evaluation_setting.json` | the adapter configuration applied to these windows |
| `prep_summary.json` | the counts in the table above |

`prep_summary.json` also carries the per-site breakdown, so the 52.3 % pass rate
can be attributed to a specific site rather than taken on trust.

---

## 7. Re-deriving a partition

The rules in §2 plus the two assignment tables in §4 are sufficient to rebuild
either partition from the raw archive. The tables are exhaustive, so the rebuild is
a lookup and does not involve a redraw. `tools/splits.py` performs that rebuild on
an origin manifest and reports the overlap counters of §2.2 and §2.3.

## 8. Attribution

ISMN requires the network to be cited together with every contributing network, and
NEON is used under CC BY 4.0. The data record carries both in `ATTRIBUTION.md`.
