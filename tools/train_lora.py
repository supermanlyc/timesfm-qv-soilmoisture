#!/usr/bin/env python3
"""Low-rank adaptation of TimesFM-2.5-200M for in-situ soil-moisture forecasting.

One run = one (configuration, split, seed) triple. The model is frozen except for
the injected LoRA matrices; the backbone weights are never updated. Validation
happens at fixed milestones and the best checkpoint is chosen on validation only —
the test partition is never read here.

The method in one paragraph. TimesFM-2.5-200M is a decoder-only patched transformer
with 20 layers. Q+V adaptation injects a rank-4 update into the query and value
projections of every layer: 2 classes x 20 layers = 40 modules, and with rank 4
each module contributes 4 x (d + d') parameters, 409,600 in total against a
2.31e8 backbone. The scaling factor is alpha/r = 2.0. Nothing else in the network
changes, so the adapted model is 0.18 % of the size of a full fine-tune.

Data layout expected under --data/<split>/:

    train_context.npy        float32 (N, 512)
    train_target.npy         float32 (N, 24)
    validation_context.npy   float32 (M, 512)
    validation_target.npy    float32 (M, 24)
    validation_index.csv     row_index,network,station,series_id

The arrays are rebuilt locally from the ISMN archive plus the partition manifests;
they are not redistributed because they hold observed values.

Example:

    python tools/train_lora.py --data data/station_safe --split station_safe \\
        --seed 20260921 --rank 4 --alpha 8 --target-modules q_proj,v_proj \\
        --out runs/station_safe/r4a8-qv/s20260921
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# cuBLAS reads this before the context is created, so it has to be set at import
# time rather than next to the other determinism switches. Without it the matmul
# path is free to pick a non-deterministic kernel and the seed stops meaning
# anything.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

MODEL_ID = "google/timesfm-2.5-200m-transformers"
MODEL_REVISION = "5a9806b9b291fad9233b5249d88263f1846304d3"

CONTEXT = 512
HORIZON = 24
BATCH = 64
TOTAL_EXAMPLES = 250_000
OPTIMIZER_STEPS = 3_907          # ceil(250,000 / 64); the tail batch holds 16
MILESTONES = (50_000, 100_000, 150_000, 200_000, 250_000)

ATTENTION_PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP_PROJECTIONS = {"fc1", "fc2"}


# --------------------------------------------------------------------------- #
# LoRA target resolution
# --------------------------------------------------------------------------- #

def resolve_lora_targets(model, classes: tuple[str, ...]) -> list[str]:
    """Return the nn.Linear modules PEFT will wrap for this list-of-suffix spec.

    PEFT matches a list of strings as name suffixes on ``nn.Linear`` modules, so the
    resolver applies that same rule rather than one of its own. Mirroring PEFT is
    what makes the resolved count and the injected model agree; an independent
    heuristic would be a second opinion, not a check.
    """
    import torch

    wanted = tuple(classes)
    unknown = set(wanted) - ATTENTION_PROJECTIONS - MLP_PROJECTIONS
    if unknown:
        raise SystemExit(f"unsupported projection class(es): {sorted(unknown)}")

    matched: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(name == target or name.endswith("." + target) for target in wanted):
            matched.append(name)
    return matched


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Forward path
# --------------------------------------------------------------------------- #

def _past_values(context):
    """TimesFM's transformers API takes one 1-D tensor per series, not a batch."""
    shape = tuple(context.shape)
    if len(shape) != 2 or shape[1] != CONTEXT:
        raise SystemExit(f"context must be (batch, {CONTEXT}), got {shape}")
    return tuple(context[i] for i in range(shape[0]))


def forward(model, context, target=None):
    """One forward pass with the frozen 512-step context."""
    kwargs = {
        "past_values": _past_values(context),
        "forecast_context_len": CONTEXT,
        "return_dict": True,
    }
    if target is not None:
        shape = tuple(target.shape)
        if len(shape) != 2 or shape[1] != HORIZON:
            raise SystemExit(f"target must be (batch, {HORIZON}), got {shape}")
        kwargs["future_values"] = target
    return model(**kwargs)


def metric_prediction(output):
    """Take exactly the 24-step horizon; never pad a short forecast."""
    prediction = getattr(output, "mean_predictions", None)
    if prediction is None:
        prediction = getattr(output, "prediction_outputs", None)
    if prediction is None:
        raise SystemExit("model output carries no prediction tensor")
    if prediction.shape[1] < HORIZON:
        raise SystemExit(f"prediction shorter than the horizon: {tuple(prediction.shape)}")
    return prediction[:, :HORIZON]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def hierarchical_metrics(predictions, targets, index_path: Path) -> dict:
    """Aggregate bottom-up: origin -> series -> station -> network, then macro-average.

    Each origin contributes its mean absolute and mean squared error over the
    24-step horizon. Those are averaged within a series, then within a station,
    then within a network. MAE is the unweighted mean over networks; RMSE is the
    square root of the unweighted mean of the per-network mean squared errors.
    Averaging bottom-up (rather than pooling every origin) stops a handful of
    long, dense series from dominating the headline number.
    """
    import numpy as np

    per_origin_abs = np.abs(predictions - targets).mean(axis=1)
    per_origin_sq = np.square(predictions - targets).mean(axis=1)

    series: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            i = int(row["row_index"])
            series[(row["network"], row["station"], row["series_id"])].append(
                (float(per_origin_abs[i]), float(per_origin_sq[i]))
            )

    stations: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for (network, station, _), values in series.items():
        stations[(network, station)].append(tuple(np.mean(values, axis=0)))

    networks: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (network, _), values in stations.items():
        networks[network].append(tuple(np.mean(values, axis=0)))

    by_network = {name: tuple(np.mean(v, axis=0)) for name, v in networks.items()}
    macro_mae = float(np.mean([v[0] for v in by_network.values()]))
    macro_rmse = float(np.sqrt(np.mean([v[1] for v in by_network.values()])))
    return {
        "macro_mae": macro_mae,
        "macro_rmse": macro_rmse,
        "support": {
            "networks": len(networks),
            "stations": len(stations),
            "series": len(series),
            "origins": int(len(predictions)),
        },
        "per_network": {
            name: {"mae": v[0], "rmse": v[1] ** 0.5} for name, v in sorted(by_network.items())
        },
    }


def is_better(candidate: dict, best: dict | None) -> bool:
    """Selection rule: lower MAE, then lower RMSE, then the earlier milestone."""
    if best is None:
        return True
    if candidate["macro_mae"] < best["macro_mae"] - 1e-6:
        return True
    if abs(candidate["macro_mae"] - best["macro_mae"]) <= 1e-6:
        if candidate["macro_rmse"] < best["macro_rmse"] - 1e-6:
            return True
        if abs(candidate["macro_rmse"] - best["macro_rmse"]) <= 1e-6:
            return candidate["completed_examples"] < best["completed_examples"]
    return False


def evaluate(model, contexts, targets, index_path: Path) -> dict:
    import numpy as np
    import torch

    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(contexts), BATCH):
            context = torch.as_tensor(
                contexts[start:start + BATCH], device="cuda", dtype=torch.bfloat16
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = metric_prediction(forward(model, context))
            outputs.append(prediction.float().cpu().numpy())
    model.train()
    return hierarchical_metrics(np.concatenate(outputs), np.asarray(targets), index_path)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def build_model(rank: int, alpha: int, dropout: float, spec: str):
    from peft import LoraConfig, get_peft_model
    from transformers import TimesFm2_5ModelForPrediction

    model = TimesFm2_5ModelForPrediction.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if spec == "all-linear":
        resolved = None
        target_modules = "all-linear"
    else:
        # Resolve on the raw model, where the projections are still nn.Linear.
        resolved = resolve_lora_targets(model, tuple(spec.split(",")))
        if not resolved:
            raise SystemExit(f"target_modules={spec!r} matched no nn.Linear module")
        target_modules = resolved
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )
    return get_peft_model(model, config), resolved


def lora_module_count(model) -> int:
    """How many Linear modules carry a LoRA pair after injection.

    PEFT replaces a targeted ``nn.Linear`` with its own wrapper class, so
    ``isinstance(module, torch.nn.Linear)`` counts zero adapted modules once
    ``get_peft_model`` has run. The wrapper is identified by the adapter containers
    it carries instead, which does not depend on the wrapper's base class.
    """
    return sum(1 for module in model.modules() if len(getattr(module, "lora_A", ())) > 0)


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def train(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from peft import get_peft_model_state_dict

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # Strict by default: a non-deterministic kernel is a hard error rather than a
    # warning, because a warning here means the seed does not reproduce the run.
    torch.use_deterministic_algorithms(True, warn_only=args.allow_nondeterministic)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model, resolved = build_model(args.rank, args.alpha, args.dropout, args.target_modules)
    if args.expect_modules:
        matched = lora_module_count(model)
        if matched != args.expect_modules:
            raise SystemExit(f"expected {args.expect_modules} LoRA modules, matched {matched}")
        if resolved is not None and len(resolved) != args.expect_modules:
            raise SystemExit(
                f"resolved {len(resolved)} target modules before injection, "
                f"expected {args.expect_modules}"
            )

    model.cuda().train()
    trainable = count_trainable(model)
    if args.expect_trainable and trainable != args.expect_trainable:
        raise SystemExit(f"expected {args.expect_trainable} trainable parameters, got {trainable}")

    write_json(out / "run_config.json", {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "split": args.split,
        "seed": args.seed,
        "rank": args.rank,
        "alpha": args.alpha,
        "scaling_alpha_over_r": args.alpha / args.rank,
        "lora_dropout": args.dropout,
        "learning_rate": args.lr,
        "target_modules": args.target_modules,
        "trainable_parameters": trainable,
        "context": CONTEXT,
        "horizon": HORIZON,
        "batch_size": BATCH,
        "total_examples": TOTAL_EXAMPLES,
        "optimizer_steps": OPTIMIZER_STEPS,
        "milestones": list(MILESTONES),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    })

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=OPTIMIZER_STEPS, eta_min=0.0
    )

    train_x = np.load(data / "train_context.npy", mmap_mode="r")
    train_y = np.load(data / "train_target.npy", mmap_mode="r")
    valid_x = np.load(data / "validation_context.npy", mmap_mode="r")
    valid_y = np.load(data / "validation_target.npy", mmap_mode="r")
    index_path = data / "validation_index.csv"

    metrics_path = out / "milestone_metrics.jsonl"
    completed, best = 0, None
    pending = list(MILESTONES)

    for start in range(0, len(train_x), BATCH):
        end = min(start + BATCH, len(train_x))
        context = torch.as_tensor(train_x[start:end], device="cuda", dtype=torch.bfloat16)
        target = torch.as_tensor(train_y[start:end], device="cuda", dtype=torch.bfloat16)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = getattr(forward(model, context, target), "loss", None)
        if loss is None or not torch.isfinite(loss):
            raise SystemExit("model returned no finite loss")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        completed += end - start

        if pending and completed >= pending[0]:
            milestone = pending.pop(0)
            metric = evaluate(model, valid_x, valid_y, index_path)
            metric.update({
                "milestone_examples": milestone,
                "completed_examples": completed,
                "optimizer_step": scheduler.last_epoch,
                "loss": float(loss.detach().cpu()),
            })
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metric, sort_keys=True) + "\n")
            if is_better(metric, best):
                # Only the adapter is kept. state_dict() would also carry the frozen
                # backbone — 884 MiB of weights that are public and pinned by revision
                # — whereas the LoRA pair is the 1.56 MiB artefact the paper reports.
                adapter = {
                    key: value.detach().to("cpu")
                    for key, value in get_peft_model_state_dict(model).items()
                }
                tmp = out / "best_adapter.tmp.pt"
                torch.save(adapter, tmp)
                os.replace(tmp, out / "best_adapter.pt")
                best = metric
                write_json(out / "best_checkpoint_metadata.json", {
                    **metric,
                    "trainable_parameter_count": trainable,
                    "checkpoint_format": "peft adapter only (lora_A, lora_B)",
                    "reload": "get_peft_model(...) then set_peft_model_state_dict(model, torch.load(path))",
                    "adapter_bytes": sum(v.numel() * v.element_size() for v in adapter.values()),
                })

    if completed < TOTAL_EXAMPLES or best is None:
        raise SystemExit(f"training stopped at {completed} examples with no checkpoint")

    write_json(out / "run_summary.json", {
        "split": args.split,
        "seed": args.seed,
        "rank": args.rank,
        "alpha": args.alpha,
        "target_modules": args.target_modules.split(","),
        "trainable_parameters": trainable,
        "best": best,
        "test_partition_read": False,
    })
    print(json.dumps({"status": "OK", "out": str(out), "macro_mae": best["macro_mae"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="directory holding the arrays for this split")
    parser.add_argument("--split", required=True, choices=("temporal_forward", "station_safe", "network_safe"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--target-modules", default="q_proj,v_proj",
                        help="comma-separated projection leaf names (default: q_proj,v_proj)")
    parser.add_argument("--expect-modules", type=int, default=0,
                        help="assert the number of LoRA-wrapped Linear modules (0 = skip)")
    parser.add_argument("--expect-trainable", type=int, default=0,
                        help="assert the trainable parameter count (0 = skip)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-nondeterministic", action="store_true",
                        help="downgrade a non-deterministic kernel from an error to a warning")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
