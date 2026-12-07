# Q+V: low-rank adaptation of TimesFM-2.5-200M for in-situ soil-moisture forecasting

TimesFM-2.5-200M is a decoder-only patched transformer with 20 layers. Q+V freezes
all of it and injects a rank-4 update into the query and value projections of every
layer — 2 classes x 20 layers = 40 modules, 409,600 trainable parameters against a
2.31 x 10^8 backbone, 0.18 %. The scaling factor is alpha/r = 2.0. Nothing else
changes.

This repository is the method end to end: the three partition protocols, the
single-run training and validation-only selection loop, the two ablation grids, and
the comparison that turns a grid into the reported table.

## Install

```bash
pip install -r requirements.txt
```

A CUDA device with bfloat16 support is required. The reference run used a 16 GB
card at batch 64, context 512, rank 4.

## Data

The raw archives are obtained from their producers. ISMN requires registration at
<https://ismn.earth>; the snapshot used here is identified by SHA-256 in
[`SPLIT_PROTOCOL.md`](SPLIT_PROTOCOL.md) §1. NEON is DP1.00094.001, used under
CC BY 4.0. Attribution for both, including every contributing ISMN network, is in
`ATTRIBUTION.md` in the data record.

The partition index — the two assignment tables, the validation and test origins,
and the NEON window manifests — is archived separately. `SPLIT_PROTOCOL.md` §4
lists the files.

The scripts read model-ready arrays that you build from the archive plus that
index. The layout is one directory per partition:

```
data/
  temporal_forward/
    train_context.npy        float32 (N, 512)
    train_target.npy         float32 (N, 24)
    validation_context.npy   float32 (M, 512)
    validation_target.npy    float32 (M, 24)
    validation_index.csv     row_index,network,station,series_id
  station_safe/
  network_safe/
```

The index file is what makes the hierarchical metrics possible: it maps every
validation row back to its network, station and series, and the aggregation walks
up that chain. It carries no observed value, so it can be shared; the arrays cannot.

## Running

Check a partition before training anything. `splits.py --check` re-derives the
partition of every row and applies four tests, exiting non-zero if any fails:

1. every row's derived partition matches the manifest's own `partition` column,
   when it has one;
2. each manifest derives to exactly one partition — a validation manifest holding a
   test origin is a labelling bug, and a bare distribution would not catch it;
3. no forecast origin appears in two manifests;
4. for `temporal_forward`, the 512-step history and the 24-step target both stay
   inside the interval of the partition the origin falls in.

The fourth is the one that matters for a forward split: an origin can sit on the
right side of a cutoff while its history reaches back across it, and that is the
window-level version of a leak.

```bash
DATA=../timesfm-qv-soilmoisture-data
python tools/splits.py --maps $DATA/splits/maps --summary
python tools/splits.py --maps $DATA/splits/maps --protocol station_safe \
    --check $DATA/splits/ismn/validation_origins.csv.gz \
            $DATA/splits/ismn/test_origins.csv.gz
python tools/splits.py --protocol temporal_forward \
    --check $DATA/splits/ismn/validation_origins.csv.gz \
            $DATA/splits/ismn/test_origins.csv.gz
```

Pass the evaluation manifests together: the duplicate test needs two files, and the
counters need more than one partition in the pool.

What the counters should read:

| protocol | station | series | network |
|---|---|---|---|
| `station_safe` | 0 | 0 | 44 |
| `network_safe` | 0 | 0 | 0 |

For both, the first two are zero by construction — the assignment table is a lookup,
so the rule cannot put a station in two partitions. They are reported because a
reader should see them, not because they can fail. `station_safe` keeps a non-zero
network counter, which is the whole reason `network_safe` exists.

`temporal_forward` is the opposite case: all three counters are non-zero by design,
because a time split re-cuts the calendar and leaves the stations in place. It is
the window test above, not the counters, that carries the guarantee there.

One run, one (configuration, partition, seed):

```bash
python tools/train_lora.py --data data/station_safe --split station_safe \
    --seed 20260921 --rank 4 --alpha 8 --target-modules q_proj,v_proj \
    --expect-modules 40 --expect-trainable 409600 \
    --out runs/station_safe/r4a8-qv/s20260921
```

The two `--expect-*` flags are worth using: the parameter count is fixed by the
architecture, so an assertion failure means the adapter was not built as intended.
`--expect-trainable` is also how the two parameter-matched module placements are
checked against each other. `--expect-modules` counts the injected wrappers, not the
original `nn.Linear` modules — PEFT replaces each targeted projection, so the count
is taken from the adapter containers the wrapper carries.

A run writes `run_config.json`, `milestone_metrics.jsonl`, `best_adapter.pt` and
`run_summary.json`. `best_adapter.pt` holds the LoRA pair only — 1.56 MiB for the
rank-4 query+value adapter — because the frozen backbone is public and pinned by
revision. Reload it with `set_peft_model_state_dict` on a model built by
`get_peft_model`. Saving `state_dict()` instead would carry 884 MiB of weights that
the Hub already serves.

A whole grid — 12 configurations x 3 partitions x 3 seeds = 108 runs:

```bash
python tools/sweep.py --grid all --data-root data --runs runs --dry-run   # print the plan
python tools/sweep.py --grid all --data-root data --runs runs
python tools/sweep.py --grid rank  --data-root data --runs runs           # 63 runs
python tools/sweep.py --grid module --data-root data --runs runs          # 54 runs
```

Each cell is a subprocess call to `train_lora.py`. A cell whose `run_summary.json`
already exists is skipped, so an interrupted grid resumes where it stopped.

The comparison:

```bash
python tools/select_candidate.py --runs runs --out selection.json --require-complete
```

## The selection rule

Selection runs on the validation partition only. Two levels:

**Within a run.** The validation metric is evaluated at five milestones (50,000,
100,000, 150,000, 200,000, 250,000 examples). A milestone fires on the first batch
whose cumulative count reaches it, so batch quantisation moves the first three by a
partial batch — to 50,048 / 100,032 / 150,016 — while 200,000 and 250,000 divide
into batches exactly and fire on the nose. The checkpoint kept is
the one with the lowest macro MAE; ties within 1e-6 fall to the lower macro RMSE,
then to the earlier milestone.

**Across configurations.** The statistic is the mean over the nine runs — three
partitions x three seeds, unweighted across partitions. Configurations are ordered
by mean macro MAE, ties broken by mean macro RMSE and then by the smaller adapter.
The reported spread is the mean of the three within-partition seed standard
deviations, not the deviation over all nine runs: pooling would fold the difference
between partitions into the error bar.

The script also prints the parameter-efficiency frontier, because the two orderings
do not have to agree. Where they disagree the cheaper adapter is the one to ship:
the rank-16 adapter was the lowest-MAE configuration on validation by a margin of
about 0.015 %, at four times the parameters of rank 4, and it was slightly worse on
two of the three partitions. The reported model is rank 4.

## The metric

Aggregation is bottom-up: origin → series → station → network. Each origin
contributes its mean absolute error and mean squared error over the 24-step
horizon; those are averaged within a series, then within a station, then within a
network. MAE is the unweighted mean over networks. RMSE is the square root of the
unweighted mean of the per-network mean squared errors.

Averaging bottom-up rather than pooling every origin stops a handful of long, dense
series from dominating the headline number. It also means the headline is not the
error of a typical observation — it is the error of a typical network. Both numbers
are in the literature; this one is the harder of the two to move.

## The grids

`tools/sweep.py` holds both grids in one place. They share an anchor — rank 4,
alpha 8, query and value — which is the reported model. Sharing the anchor is what
makes them comparable rather than merely adjacent.

| grid | configurations | question |
|---|---|---|
| rank | r2/a4, r4/a8, r8/a16, r16/a32, r4/a4, r4/a16, r4/a32 | how much rank, and does the scaling factor matter on its own? The first four hold alpha/r at 2; the last three move it at fixed rank |
| module | q, v, q+v, q+k+v+o, fc1+fc2, all-linear | where does the update belong, at fixed rank 4 and alpha 8? |

Query+value at rank 4 is 409,600 parameters and so is fc1+fc2 at rank 4, because
the attention and MLP blocks of this backbone are both 1280 wide. A difference
between those two rows is a difference in placement, not in capacity. The
`--expect-trainable` assertion is what keeps that claim honest.

## Layout

```
tools/splits.py            the three protocols, as a checker
tools/train_lora.py        one run: adapt, train, select on validation
tools/sweep.py             the two grids and the driver that runs them
tools/select_candidate.py  a finished grid -> the comparison table
SPLIT_PROTOCOL.md          the partition rules, in full
```

## Licence and citation

MIT for the code, CC BY 4.0 for the data record. The ISMN and NEON source archives
are covered by neither and are obtained from their producers.

See [`CITATION.cff`](CITATION.cff).
