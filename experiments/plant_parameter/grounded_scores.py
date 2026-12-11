"""Calculate GROUNDED RMSE and paired site-bootstrap intervals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ARMS = ("raw", "corrnet", "dualres", "corrnet_dualres", "bm3d")
COMPARISONS = (("corrnet", "raw"), ("dualres", "raw"), ("corrnet_dualres", "raw"),
               ("corrnet_dualres", "corrnet"), ("corrnet_dualres", "dualres"),
               ("bm3d", "raw"), ("dualres", "bm3d"), ("corrnet_dualres", "bm3d"))


def rmse(truth, predicted):
    return float(np.sqrt(np.mean((truth - predicted) ** 2)))


def scoresFor(predictions, bootstrap=2000, seed=42):
    if predictions["esu_id"].isna().any() or predictions["esu_id"].duplicated().any():
        raise ValueError("Predictions must have one row per ESU")
    if predictions["site"].isna().any():
        raise ValueError("Every prediction must have a site")
    sites = predictions["site"].astype(str).to_numpy()
    uniqueSites = np.unique(sites)
    blocks = [np.flatnonzero(sites == site) for site in uniqueSites]
    rng = np.random.default_rng(seed)
    samples = []
    if len(blocks) >= 3:
        for _ in range(bootstrap):
            chosen = rng.integers(len(blocks), size=len(blocks))
            samples.append(np.concatenate([blocks[i] for i in chosen]))

    scores, comparisons = [], []
    for trait in ("lai", "laie", "fapar", "fcover"):
        target = pd.to_numeric(predictions[trait], errors="coerce").to_numpy(float)
        values = {}
        applicable = {}
        for arm in ARMS:
            predictionTrait = "lai" if trait == "laie" else trait
            value = pd.to_numeric(predictions[f"{arm}__pred_{predictionTrait}"], errors="coerce").to_numpy(float)
            flagColumn = f"{arm}__applicable"
            if flagColumn in predictions:
                available = predictions[flagColumn].astype(str).str.lower().isin(("true", "1", "1.0")).to_numpy()
            else:
                available = np.ones(len(predictions), dtype=bool)
            if arm == "raw" and not available.all():
                raise ValueError("Raw predictions must be available for the full cohort")
            if np.any(available & np.isfinite(target) & ~np.isfinite(value)):
                raise ValueError(f"Missing {arm}/{trait} predictions")
            if arm != "raw":
                value = np.where(available, value, values["raw"])
            values[arm] = value
            applicable[arm] = available
        finite = np.isfinite(target)
        for arm in ARMS:
            finite &= np.isfinite(values[arm])
        if not finite.any():
            continue
        for arm in ARMS:
            applied = finite & applicable[arm]
            scores.append({"trait": trait, "arm": arm, "n": int(finite.sum()),
                           "n_sites": int(len(np.unique(sites[finite]))), "n_applied": int(applied.sum()),
                           "rmse": rmse(target[finite], values[arm][finite])})
        for armA, armB in COMPARISONS:
            delta = rmse(target[finite], values[armA][finite]) - rmse(target[finite], values[armB][finite])
            boot = []
            for sample in samples:
                sample = sample[finite[sample]]
                if len(sample):
                    boot.append(rmse(target[sample], values[armA][sample]) -
                                rmse(target[sample], values[armB][sample]))
            low, high = np.percentile(boot, [2.5, 97.5]) if len(boot) >= 20 else (np.nan, np.nan)
            comparisons.append({"trait": trait, "arm_a": armA, "arm_b": armB, "n": int(finite.sum()),
                                "delta_rmse": delta, "ci_low": low, "ci_high": high})
    return pd.DataFrame(scores), pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must not be negative")
    predictions = pd.read_csv(args.predictions, dtype={"esu_id": str})
    scores, comparisons = scoresFor(predictions, args.bootstrap, args.seed)
    folder = args.predictions.parent
    scores.to_csv(folder / "scores.csv", index=False)
    comparisons.to_csv(folder / "paired_differences.csv", index=False)
    print(scores.to_string(index=False))
    print(f"Saved scores and paired differences to {folder}")
    if predictions["site"].nunique() < 3:
        print("Fewer than three sites: site-bootstrap intervals were not calculated.")


if __name__ == "__main__":
    main()
