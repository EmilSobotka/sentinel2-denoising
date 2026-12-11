import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/plant_parameter/data"
DOWNLOADER = ROOT / "src/data/download_sentinel2.py"
WINDOW_DAYS = 45  #context range for CorrNet


def loadMatchups():
    cohort = pd.read_csv(DATA / "cohort.csv", dtype=str)  #evaluated measurements
    matchups = pd.read_csv(DATA / "matchups.csv", dtype={"esu_id": str})
    if cohort["esu_id"].duplicated().any() or matchups["esu_id"].duplicated().any():
        raise ValueError("ESU identifiers must be unique in the cohort and matchups")

    joined = cohort.merge(matchups, on="esu_id", suffixes=("", "_matchup"), how="left", validate="one_to_one")
    if joined["item_id_matchup"].isna().any():
        raise ValueError("Some cohort measurements are missing matchup information")

    for column in ("window_id", "item_id"):  #both files must agree
        if not joined[column].astype(str).equals(joined[column + "_matchup"].astype(str)):
            raise ValueError(f"Cohort and matchup {column} values do not match")
    return joined.drop(columns=["window_id_matchup", "item_id_matchup"])


def selectObservations(manifest, targetIds):
    observations = manifest["observations"]

    datetimes = []
    byId = {}  #item id -> index
    for i, row in enumerate(observations):
        datetimes.append(row["datetime"])
        byId[row["item_id"]] = i
    dates = pd.to_datetime(datetimes, utc=True)

    if len(byId) != len(observations):
        raise ValueError("A scene ID occurs more than once in the manifest")
    missing = set(targetIds) - set(byId)
    if missing:
        raise ValueError(f"Target scenes missing from manifest: {sorted(missing)}")

    selected = set()
    for item in targetIds:  #all dates near any target
        nearby = abs(dates - dates[byId[item]]) <= pd.Timedelta(days=WINDOW_DAYS)
        for i, isNear in enumerate(nearby):
            if isNear:
                selected.add(i)

    kept = []
    for i in sorted(selected):  #keep manifest order
        kept.append(observations[i])
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true", help="select all 3,243 matchups")
    choice.add_argument("--limit", type=int, help="select this many matchups")
    choice.add_argument("--esu", nargs="+", help="select specific ESU IDs")
    parser.add_argument("--offset", type=int, default=0, help="skip this many matchups before --limit")
    parser.add_argument("--out", type=Path, default=ROOT / "data_downloads/grounded")
    parser.add_argument("--dry-run", action="store_true", help="list the selection without downloading")
    parser.add_argument("--list-only", action="store_true", help="save matchups and manifests without downloading")
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--offset must be nonnegative and --limit must be positive")
    if args.offset and args.limit is None:
        parser.error("--offset requires --limit")

    matchups = loadMatchups()  #filtered by --esu or --limit
    if args.esu:
        missing = set(args.esu) - set(matchups["esu_id"])
        if missing:
            parser.error(f"Unknown ESU IDs: {', '.join(sorted(missing))}")
        matchups = matchups[matchups["esu_id"].isin(args.esu)]
    elif args.limit is not None:
        matchups = matchups.iloc[args.offset:args.offset + args.limit]
    if matchups.empty:
        parser.error("The selection contains no matchups")

    plans = []  #per window: key, matchups, cut-down manifest
    for key, group in matchups.groupby("window_key", sort=True):
        manifest = json.loads((DATA / "manifests" / f"{key}.json").read_text(encoding="utf-8"))
        if set(group["window_id"].astype(str)) != {str(manifest["site"]["window_id"])}:
            raise ValueError(f"Window ID differs from manifest: {key}")
        manifest["observations"] = selectObservations(manifest, group["item_id"].tolist())
        plans.append((key, group, manifest))

    print(f"Selected {len(matchups)} matchups in {len(plans)} windows", flush=True)
    for key, group, manifest in plans:
        print(f"  {key}: {len(group)} matchups, {len(manifest['observations'])} observations", flush=True)
    if args.dry_run:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    selectedPath = args.out / "matchups.csv"  #rerun must match it
    if selectedPath.exists():
        existing = pd.read_csv(selectedPath, dtype=str, keep_default_na=False)
        wanted = matchups.fillna("").astype(str).reset_index(drop=True)
        if list(existing.columns) != list(wanted.columns) or not existing.equals(wanted):
            raise ValueError("Output contains a different selection; choose another --out folder")
    else:
        matchups.to_csv(selectedPath, index=False)

    manifestDir = args.out / "manifests"
    manifestDir.mkdir(exist_ok=True)
    for number, (key, _, manifest) in enumerate(plans, 1):
        manifestPath = manifestDir / f"{key}.json"
        manifestPath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if args.list_only:
            continue
        print(f"Window {number}/{len(plans)}: {key}", flush=True)
        command = [sys.executable, str(DOWNLOADER), "--manifest", str(manifestPath),
                   "--out", str(args.out / "windows" / key)]
        subprocess.run(command, check=True)  #download window

    if args.list_only:
        print(f"Saved matchups and manifests to {args.out}", flush=True)
    else:
        print(f"Saved matchups and imagery to {args.out}", flush=True)


if __name__ == "__main__":
    main()