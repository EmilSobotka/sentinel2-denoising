"""Run SL2P on the field spectra saved by the cluster evaluation."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import grounded_io as gio
from retrieval import SL2P


ROOT = Path(__file__).resolve().parents[2]
TRAITS = ("lai", "fapar", "fcover")
ARMS = ("raw", "corrnet", "dualres", "corrnet_dualres", "bm3d")


def isTrue(value):
    return str(value).strip().lower() in ("true", "1", "1.0")


def fileHash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def spectrumAndAngles(row):
    spectrum = pd.to_numeric(row[list(gio.SL2P_ORDER)], errors="coerce").to_numpy(dtype=float)
    angles = pd.to_numeric(row[["geom_vz", "geom_sz", "geom_raa"]], errors="coerce").to_numpy(dtype=float)
    return spectrum, angles


def readSpectra(paths, matchups):
    #Each cluster file contains the spectra of one window, for several arms.
    selected = set(matchups["esu_id"])
    windows = set(matchups["window_id"].astype(str))
    files = set()
    for path in paths:
        if path.is_file():
            files.add(path.resolve())
        elif path.is_dir():
            for window in windows:
                candidate = path / f"{window}.csv"
                if candidate.is_file():
                    files.add(candidate.resolve())
        else:
            raise FileNotFoundError(f"Spectra path not found: {path}")
    if not files:
        raise FileNotFoundError("No window spectra CSVs found in the supplied paths")

    required = {"esu_id", "window_id", "item_id", "arm", "reduce_method", "applicable",
                "footprint_ok", "geom_vz", "geom_sz", "geom_raa", *gio.SL2P_ORDER}
    spectra = {}
    usedFiles = []
    for path in sorted(files):
        table = pd.read_csv(path, dtype={"esu_id": str, "window_id": str, "item_id": str}, low_memory=False)
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        table = table.loc[table["esu_id"].isin(selected) & table["arm"].isin(ARMS) &
                          table["reduce_method"].eq("centres_inside")]
        if table.empty:
            continue
        usedFiles.append(path)
        for _, row in table.iterrows():
            key = (row["esu_id"], row["arm"])
            if key in spectra:
                previous = spectra[key]
                if (str(previous["item_id"]) != str(row["item_id"]) or
                    str(previous["window_id"]) != str(row["window_id"]) or
                    isTrue(previous["applicable"]) != isTrue(row["applicable"])):
                    raise ValueError(f"Conflicting saved spectra for {key}")
                if isTrue(row["applicable"]):
                    first, firstAngles = spectrumAndAngles(previous)
                    second, secondAngles = spectrumAndAngles(row)
                    if not (np.allclose(first, second, atol=1e-7, rtol=1e-7, equal_nan=True) and
                            np.allclose(firstAngles, secondAngles, atol=1e-7, rtol=1e-7, equal_nan=True) and
                            isTrue(previous["footprint_ok"]) == isTrue(row["footprint_ok"])):
                        raise ValueError(f"Conflicting saved spectra for {key}")
            else:
                spectra[key] = row
    return spectra, usedFiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matchups", type=Path, required=True, help="frozen or selected matchup CSV")
    parser.add_argument("--spectra", type=Path, nargs="+", required=True,
                        help="cluster spectra directories or individual CSV files")
    parser.add_argument("--out", type=Path, required=True, help="new predictions CSV")
    parser.add_argument("--verify-paper", action="store_true", help="compare predictions with saved paper values")
    args = parser.parse_args()
    provenance = args.out.with_name(args.out.stem + "_provenance.json")
    if args.out.exists() or provenance.exists():
        raise FileExistsError("Output or its provenance already exists; choose another --out")
    matchups = pd.read_csv(args.matchups, dtype={"esu_id": str})
    if matchups.empty or matchups["esu_id"].isna().any() or matchups["esu_id"].duplicated().any():
        raise ValueError("Matchups must contain unique ESU IDs")
    reference = ROOT / "experiments/plant_parameter/data/paper_predictions.csv"
    paper = pd.read_csv(reference, dtype={"esu_id": str}, low_memory=False)
    columns = ["esu_id", "site", "window_id", "item_id", "lai", "laie", "fapar", "fcover", "corrnet__applicable"]
    data = matchups.merge(paper[columns], on="esu_id", how="left", suffixes=("", "_paper"),
                          validate="one_to_one", indicator=True)
    if not (data["_merge"] == "both").all():
        raise ValueError("A matchup is missing from the frozen paper cohort")
    for column in ("site", "window_id", "item_id"):
        if column in matchups and not (data[column].astype(str) == data[column + "_paper"].astype(str)).all():
            raise ValueError(f"Matchup {column} differs from the frozen paper cohort")
    spectra, usedFiles = readSpectra(args.spectra, data)
    model = SL2P(ROOT / "external/SL2P-PYTHON", variables=TRAITS)
    results = []
    for _, field in data.iterrows():
        esuId = field["esu_id"]
        used = isTrue(field["corrnet__applicable"])
        result = {"esu_id": esuId, "window_key": field.get("window_key", field["window_id"]),
                  "window_id": field["window_id"], "item_id": field["item_id"], "site": field["site"],
                  "corrnet__applicable": used}
        for trait in ("lai", "laie", "fapar", "fcover"):
            result[trait] = field[trait]
        for arm in ARMS:
            source = arm
            if not used and arm == "corrnet":
                source = "raw"
            elif not used and arm == "corrnet_dualres":
                source = "dualres"
            row = spectra.get((esuId, source))
            if row is None or not isTrue(row["applicable"]):
                raise ValueError(f"Missing applicable {source} spectrum for ESU {esuId}")
            if str(row["window_id"]) != str(field["window_id"]) or str(row["item_id"]) != str(field["item_id"]):
                raise ValueError(f"Saved spectrum does not match ESU {esuId}")
            if not isTrue(row["footprint_ok"]):
                raise ValueError(f"Saved {source} footprint failed the SCL criteria for ESU {esuId}")
            spectrum, angles = spectrumAndAngles(row)
            if not np.isfinite(spectrum).all() or not np.isfinite(angles).all():
                raise ValueError(f"Missing {source} spectrum or angles for ESU {esuId}")
            predictions, _ = model.predict(spectrum[None, :], angles[None, :])
            for trait in TRAITS:
                value = float(predictions[trait][0])
                if not np.isfinite(value):
                    raise ValueError(f"Non-finite {arm}/{trait} prediction for ESU {esuId}")
                result[f"{arm}__pred_{trait}"] = value
        results.append(result)
        print(f"[{len(results)}/{len(data)}] ESU {esuId}", flush=True)

    resultTable = pd.DataFrame(results)
    if args.verify_paper:
        comparison = resultTable.merge(paper, on="esu_id", suffixes=("", "_paper"), validate="one_to_one")
        largest = 0.0
        for arm in ARMS:
            for trait in TRAITS:
                name = f"{arm}__pred_{trait}"
                expected = pd.to_numeric(comparison[name + "_paper"], errors="coerce").to_numpy(float)
                if arm == "corrnet":
                    available = comparison["corrnet__applicable"].map(isTrue).to_numpy()
                    raw = pd.to_numeric(comparison[f"raw__pred_{trait}_paper"], errors="coerce").to_numpy(float)
                    expected = np.where(available, expected, raw)
                actual = comparison[name].to_numpy(float)
                if not np.allclose(actual, expected, atol=1e-5, rtol=1e-5, equal_nan=False):
                    raise ValueError(f"{arm}/{trait} differs from the saved paper predictions")
                largest = max(largest, float(np.max(np.abs(actual - expected))))
        print(f"Paper predictions match; largest absolute difference: {largest:.8g}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sl2p = ROOT / "external/SL2P-PYTHON"
    resources = [path for path in sl2p.rglob("*") if path.is_file() and path.suffix in (".py", ".pkl")]
    resources.append(Path(__file__).with_name("retrieval.py"))
    info = {"mode": "saved field spectra", "matchups_sha256": fileHash(args.matchups),
            "paper_predictions_sha256": fileHash(reference),
            "spectra_sha256": {str(path): fileHash(path) for path in usedFiles},
            "sl2p_sha256": {str(path.relative_to(ROOT)): fileHash(path) for path in sorted(resources)},
            "versions": {name: version(name) for name in ("numpy", "pandas")},
            "fallback": "raw for CorrNet; DualRes on raw for combination when CorrNet was unavailable"}
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        resultTable.to_csv(stream, index=False)
    with provenance.open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2)
        stream.write("\n")
    print(f"Saved {len(results)} predictions to {args.out}")


if __name__ == "__main__":
    main()
