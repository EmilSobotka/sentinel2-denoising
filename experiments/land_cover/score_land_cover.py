import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import RankedScores
from experiment_utils import ARMS

HERE = Path(__file__).resolve().parent
METRICS = ("ap_macro", "ap_micro", "f1_macro", "f1_micro")
FLAGGED = {"33TWN_2017-12-19", "34TCR_2017-12-06", "35VNJ_2018-05-15"}
def calculate(y, pred, groups, nboot, seed, run_type, seeds, population):
    unique, inv = np.unique(groups, return_inverse=True)
    if len(unique) < 1 or (nboot and len(unique) < 2):
        raise ValueError(f"Not enough tile-dates for scoring: {population}")
    nseed = len(seeds)
    narm = len(ARMS)
    nmetric = len(METRICS)
    ranks = [
        [RankedScores(y, pred[i, j], inv) for j in range(narm)] for i in range(nseed)
    ]
    point = np.stack(
        [[obj.values(np.ones(len(unique), dtype=int)) for obj in row] for row in ranks]
    )
    rng = np.random.default_rng(seed)
    boots = np.empty((nboot, narm, nmetric), np.float32)
    started = time.monotonic()
    for b in range(nboot):
        weights = np.bincount(
            rng.integers(len(unique), size=len(unique)), minlength=len(unique)
        )
        scores = np.stack([[obj.values(weights) for obj in row] for row in ranks])
        boots[b] = np.nanmean(scores, axis=0)
        if (b + 1) % 25 == 0 or b + 1 == nboot:
            done = b + 1
            fraction = done / nboot
            filled = int(20 * fraction)
            eta = (time.monotonic() - started) * (nboot - done) / done
            print(
                f'[{run_type}/{population}] [{"#"*filled}{"-"*(20-filled)}] '
                f"{done}/{nboot} ({fraction:.0%}), ETA {eta/60:.1f} min",
                flush=True,
            )
    rows = []
    pairs = []
    per_seed = []
    for j, arm in enumerate(ARMS):
        for k, metric in enumerate(METRICS):
            vals = point[:, j, k]
            lo, hi = (
                np.nanpercentile(boots[:, j, k], [2.5, 97.5])
                if nboot
                else (np.nan, np.nan)
            )
            rows.append(
                dict(
                    comparison=run_type,
                    population=population,
                    arm=arm,
                    metric=metric,
                    n=len(y),
                    n_tile_dates=len(unique),
                    n_seeds=nseed,
                    mean=float(np.nanmean(vals)),
                    seed_sd=float(np.nanstd(vals, ddof=1)) if nseed > 1 else None,
                    ci_low=float(lo),
                    ci_high=float(hi),
                )
            )
            for i, s in enumerate(seeds):
                per_seed.append(
                    dict(
                        comparison=run_type,
                        population=population,
                        arm=arm,
                        metric=metric,
                        seed=s,
                        value=float(vals[i]),
                    )
                )
    for j, i in itertools.combinations(range(narm), 2):
        for k, metric in enumerate(METRICS):
            delta = point[:, i, k] - point[:, j, k]
            boot = boots[:, i, k] - boots[:, j, k]
            lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if nboot else (np.nan, np.nan)
            pairs.append(
                dict(
                    comparison=run_type,
                    population=population,
                    arm_a=ARMS[i],
                    arm_b=ARMS[j],
                    metric=metric,
                    n=len(y),
                    n_tile_dates=len(unique),
                    n_seeds=nseed,
                    difference=float(np.nanmean(delta)),
                    seed_sd=float(np.nanstd(delta, ddof=1)) if nseed > 1 else None,
                    ci_low=float(lo),
                    ci_high=float(hi),
                )
            )
    return rows, pairs, per_seed


def readPredictions(path, retrained):
    with np.load(path, allow_pickle=False) as data:
        ids = data["patch_ids"].astype(str)
        labels = data["labels"].astype(np.int8)
        enabled = data["correction_enabled"].astype(bool)
        names = {arm: f"{arm}_{arm}" if retrained else arm for arm in ARMS}
        predictions = {arm: data[key].copy() for arm, key in names.items()}
    if len(set(ids)) != len(ids) or labels.shape != (len(ids), 19):
        raise ValueError(f"Invalid IDs or labels in {path}")
    order = np.argsort(ids)
    return ids[order], labels[order], enabled[order], {arm: predictions[arm][order] for arm in ARMS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=HERE / "data/predictions")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=0, help="Use 1000 for the paper's intervals")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 0 or 0 < args.bootstrap < 20:
        parser.error("Use zero or at least 20 bootstrap draws")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Output folder is not empty; choose a new folder")

    meta = pd.read_csv(HERE / "data/test_patches.csv", dtype={"patch_id": str, "tile_date": str})
    if meta.patch_id.duplicated().any():
        raise ValueError("Test list contains duplicate patch IDs")
    meta = meta.set_index("patch_id")
    ids, labels, enabled, fixed = readPredictions(args.predictions / "frozen.npz", False)
    trained = []
    for seed in range(42, 47):
        otherIds, otherLabels, otherEnabled, outputs = readPredictions(args.predictions / f"seed_{seed}.npz", True)
        if not (np.array_equal(ids, otherIds) and np.array_equal(labels, otherLabels)
                and np.array_equal(enabled, otherEnabled)):
            raise ValueError(f"Predictions or labels differ for seed {seed}")
        trained.append(np.stack([outputs[arm] for arm in ARMS]))
    if not set(ids).issubset(set(meta.index)):
        raise ValueError("Predictions contain unknown test patch IDs")
    groups = meta.loc[ids, "tile_date"].to_numpy()
    populations = {
        "deployed_all": np.ones(len(ids), dtype=bool),
        "corrected_aligned": enabled,
        "deployed_without_flagged_dates": ~np.isin(groups, list(FLAGGED)),
    }
    results, differences, perSeed = [], [], []
    comparisons = [
        ("scratch", np.stack(trained), [42, 43, 44, 45, 46]),
        ("frozen", np.stack([np.stack([fixed[arm] for arm in ARMS])]), ["fixed"]),
    ]
    for name, predictions, seeds in comparisons:
        for population, mask in populations.items():
            if not mask.any():
                print(f"{name}, {population}: no patches; skipping", flush=True)
                continue
            print(f"{name}, {population}: {mask.sum()} patches", flush=True)
            rows, pairs, individual = calculate(labels[mask], predictions[:, :, mask, :], groups[mask],
                                                args.bootstrap, args.seed, name, seeds, population)
            results.extend(rows)
            differences.extend(pairs)
            perSeed.extend(individual)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out / "scores.csv", index=False)
    pd.DataFrame(differences).to_csv(args.out / "paired_differences.csv", index=False)
    pd.DataFrame(perSeed).to_csv(args.out / "scores_by_seed.csv", index=False)
    print(f"Saved scores in {args.out}")


if __name__ == "__main__":
    main()


