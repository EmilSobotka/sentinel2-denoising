"""Run the five plant-parameter methods on a downloaded GROUNDED batch."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

#Keep native libraries from starting many threads per BM3D worker.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import grounded_io as gio
from retrieval import SL2P
from run_sl2p_batch import fieldSpectrum


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/models/dualres_bsn"))
from infer import DualResDenoiser
import bm3d_baseline

TRAITS = ("lai", "fapar", "fcover")
ARMS = ("raw", "corrnet", "dualres", "corrnet_dualres", "bm3d")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def isTrue(value):
    return str(value).strip().lower() in ("true", "1", "1.0")


def checkInputs(batch, reference):
    matchups = pd.read_csv(batch / "matchups.csv", dtype={"esu_id": str})
    saved = pd.read_csv(reference, dtype={"esu_id": str}, low_memory=False)
    if matchups.empty or matchups["esu_id"].isna().any() or matchups["esu_id"].duplicated().any():
        raise ValueError("The matchup list must contain unique ESU IDs")
    columns = ["esu_id", "site", "window_id", "item_id", "lai", "laie", "fapar", "fcover", "corrnet__applicable"]
    if saved["esu_id"].isna().any() or saved["esu_id"].duplicated().any():
        raise ValueError("Saved paper results must contain unique ESU IDs")
    data = matchups.merge(saved[columns], on="esu_id", how="left", suffixes=("", "_paper"),
                          validate="one_to_one", indicator=True)
    if not (data["_merge"] == "both").all():
        raise ValueError("Some matchups have no saved paper reference")
    data = data.drop(columns="_merge")
    for column in ("site", "window_id", "item_id"):
        if not (data[column].astype(str) == data[column + "_paper"].astype(str)).all():
            raise ValueError(f"Matchup {column} differs from the saved paper records")
    for column in ("window_key", "window_id", "item_id", "lat", "lon", "footprint_m", "corrnet__applicable"):
        if column not in data or data[column].isna().any():
            raise ValueError(f"Missing matchup information: {column}")
    for key in data["window_key"].unique():
        folder = batch / "windows" / str(key)
        if not (folder / "done.json").is_file():
            raise FileNotFoundError(f"Window download is incomplete: {folder}")
    return data


def corrnetFields(window, itemId, device):
    #CorrNet and DualRes have modules with the same names, so run CorrNet separately.
    with tempfile.TemporaryDirectory(prefix="grounded_corrnet_") as temp:
        output = Path(temp) / "correction.npz"
        subprocess.run([sys.executable, str(Path(__file__).with_name("corrnet_correction.py")),
                        "--window", str(window), "--item", itemId, "--out", str(output),
                        "--device", device], check=True)
        with np.load(output, allow_pickle=False) as data:
            return data["delta10"].copy(), data["delta20"].copy()


def findSavedCorrection(roots, windowKey, windowId, stem, itemId):
    #Accept window directories or roots containing window/corrected folders.
    found = {}
    for root in roots:
        candidates = [root / windowKey, root / windowId]
        if root.name in (windowKey, windowId):
            candidates.append(root)
        for folder in candidates:
            path = folder / "corrected" / f"{stem}.npz"
            if not path.is_file():
                continue
            seriesPath = folder / "series.csv"
            if not seriesPath.is_file():
                raise FileNotFoundError(f"Missing correction series: {seriesPath}")
            series = pd.read_csv(seriesPath, dtype={"item_id": str})
            rows = series.loc[series["item_id"] == itemId]
            if len(rows) != 1 or not isTrue(rows.iloc[0]["applied"]):
                raise ValueError(f"Saved correction is not marked applied: {itemId} in {seriesPath}")
            found[path.resolve()] = path
    if len(found) != 1:
        raise ValueError(f"Expected one saved CorrNet correction for {windowKey}/{itemId}; found {len(found)}")
    return next(iter(found.values()))


def savedCorrnetFields(path, height, width):
    #Reconstruct the original broad correction at 10 m and 20 m.
    with np.load(path, allow_pickle=False) as data:
        if "gain" in data:
            raise ValueError(f"Gain corrections are not supported: {path}")
        cells = torch.from_numpy(data["delta_cells"].astype(np.float32))
        spectra = torch.from_numpy(data["spectra"].astype(np.float32))
        row, col, h, w = map(int, data["crop"])
        if row < 0 or col < 0 or h <= 0 or w <= 0 or row + h > height or col + w > width:
            raise ValueError(f"Saved correction crop is outside the image: {path}")
        field = torch.einsum("khw,kc->chw", cells, spectra)[None]
        delta10 = F.interpolate(field, size=(2 * h, 2 * w), mode="bilinear", align_corners=False)[0].numpy()
        delta20 = F.interpolate(field, size=(h, w), mode="bilinear", align_corners=False)[0].numpy()
        if "input_policy" in data and str(data["input_policy"]) in ("ocm-v1", "ocm-only-v1"):
            valid = data["target_valid"].astype(bool)
            delta20 *= valid[None]
            delta10 *= valid.repeat(2, 0).repeat(2, 1)[None]
    full10 = np.full((12, 2 * height, 2 * width), np.nan, np.float32)
    full20 = np.full((12, height, width), np.nan, np.float32)
    full10[:, 2 * row:2 * (row + h), 2 * col:2 * (col + w)] = delta10
    full20[:, row:row + h, col:col + w] = delta20
    return full10, full20


def correctBands(image, delta10, delta20):
    indices10 = [gio.CORR_BANDS.index(band) for band in gio.N10]
    indices20 = [gio.CORR_BANDS.index(band) for band in gio.N20]
    return image.r10 - delta10[indices10], image.r20 - delta20[indices20]


def saveScene(path, rows):
    #A complete per-scene file can be reused after an interruption.
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=ROOT / "data_downloads/grounded_10")
    parser.add_argument("--out", type=Path, help="run folder (default: plant_parameter_run in batch)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bm3d-workers", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--corrnet-corrections", type=Path, action="append", default=[],
                        help="root containing saved window/corrected files; repeat for additional roots")
    args = parser.parse_args()
    if args.bm3d_workers < 1 or args.torch_threads < 1:
        parser.error("Worker and thread counts must be positive")
    torch.set_num_threads(args.torch_threads)
    reference = ROOT / "experiments/plant_parameter/data/paper_predictions.csv"
    data = checkInputs(args.batch, reference)
    out = args.out if args.out else args.batch / "plant_parameter_run"
    out.mkdir(parents=True, exist_ok=True)
    inputs = {
        "matchups": args.batch / "matchups.csv", "paper_predictions": reference,
        "corrnet_checkpoint": ROOT / "models/corrnet/corrnet_fine80_best.pt",
        "dualres_checkpoint": ROOT / "models/dualres_bsn/dualres_c0_best.pt",
    }
    correctionPaths = {}
    if args.corrnet_corrections:
        for (key, itemId), fields in data.groupby(["window_key", "item_id"], sort=False):
            if not fields["corrnet__applicable"].map(isTrue).any():
                continue
            window = gio.Window(args.batch / "windows" / str(key))
            path = findSavedCorrection(args.corrnet_corrections, str(key), str(fields.iloc[0]["window_id"]),
                                       window.stem(itemId), itemId)
            correctionPaths[(key, itemId)] = path
            inputs[f"saved_corrnet_{key}_{itemId}"] = path
    code = [Path(__file__), Path(__file__).with_name("corrnet_correction.py"),
            Path(__file__).with_name("bm3d_baseline.py"), Path(__file__).with_name("grounded_io.py"),
            Path(__file__).with_name("grounded_reduce.py"), Path(__file__).with_name("retrieval.py"),
            Path(__file__).with_name("run_sl2p_batch.py")]
    for folder in (ROOT / "src/models/corrnet", ROOT / "src/models/dualres_bsn", ROOT / "external/SL2P-PYTHON"):
        for path in folder.rglob("*"):
            if path.is_file() and (path.suffix == ".py" or path.suffix == ".pkl"):
                code.append(path)
    for key in data["window_key"].unique():
        inputs[f"window_{key}"] = args.batch / "windows" / str(key) / "download_manifest.json"
    config = {"input_hashes": {key: digest(path) for key, path in inputs.items()},
              "code_hashes": {str(path.relative_to(ROOT)): digest(path) for path in sorted(code)},
              "corrnet_source": "saved" if args.corrnet_corrections else "regenerated",
              "device": args.device, "bm3d_workers": args.bm3d_workers,
              "torch_threads": args.torch_threads, "python": sys.version,
              "versions": {name: version(name) for name in ("numpy", "pandas", "torch", "scipy", "bm3d", "bm4d", "pyproj")}}
    configPath = out / "run_config.json"
    sceneDir = out / "scenes"
    if configPath.exists():
        if json.loads(configPath.read_text(encoding="utf-8")) != config:
            raise ValueError("Inputs, code or settings changed; choose another --out folder")
    else:
        if any(out.iterdir()):
            raise ValueError("Output folder is not empty; choose another --out folder")
        configPath.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    sceneDir.mkdir(exist_ok=True)

    model = SL2P(ROOT / "external/SL2P-PYTHON", variables=TRAITS)
    denoiser = DualResDenoiser.fromCkpt(ROOT / "models/dualres_bsn/dualres_c0_best.pt",
                                       device=args.device, mode="posterior", sigmaMode="estimate",
                                       grid=8, passBatch=1)
    groups = list(data.groupby(["window_key", "item_id"], sort=False))
    results = []
    for number, ((key, itemId), fields) in enumerate(groups, 1):
        sceneName = hashlib.sha256(f"{key}\n{itemId}".encode()).hexdigest()
        scenePath = sceneDir / f"{sceneName}.csv"
        print(f"[{number}/{len(groups)}] {key} {itemId}: {len(fields)} matchups", flush=True)
        folder = args.batch / "windows" / str(key)
        window = gio.Window(folder)
        if set(fields["window_id"].astype(str)) != {str(window.site["window_id"])}:
            raise ValueError(f"Window metadata does not match: {key}")
        if scenePath.exists():
            cached = pd.read_csv(scenePath, dtype={"esu_id": str})
            if len(cached) != len(fields) or set(cached["esu_id"]) != set(fields["esu_id"]):
                raise ValueError(f"Incomplete saved scene results: {scenePath}")
            results.extend(cached.to_dict("records"))
            print("  Reused saved results", flush=True)
            continue
        image = gio.readDate(window, itemId)
        angles = np.asarray([window.geometry(itemId)], dtype=float)
        if not np.isfinite(angles).all():
            raise ValueError(f"Missing observation geometry: {itemId}")
        applicable = fields["corrnet__applicable"].map(isTrue)
        arms = {"raw": (image.r10, image.r20)}
        if applicable.any():
            if args.corrnet_corrections:
                print("  Reading saved CorrNet correction", flush=True)
                delta10, delta20 = savedCorrnetFields(correctionPaths[(key, itemId)],
                                                       image.scl.shape[0], image.scl.shape[1])
            else:
                print("  Running CorrNet", flush=True)
                delta10, delta20 = corrnetFields(folder, itemId, args.device)
            arms["corrnet"] = correctBands(image, delta10, delta20)
        print("  Running DualRes-BSN", flush=True)
        arms["dualres"] = denoiser.denoise(image.r10, image.r20, scl=image.scl)
        if applicable.any():
            print("  Running CorrNet + DualRes-BSN", flush=True)
            arms["corrnet_dualres"] = denoiser.denoise(*arms["corrnet"], scl=image.scl)
        print("  Running BM3D", flush=True)
        arms["bm3d"] = bm3d_baseline.denoise(image.r10, image.r20, image.scl, args.bm3d_workers)
        stacks = {}
        for arm, (r10, r20) in arms.items():
            stacks[arm] = gio.sl2pStack20(r10, r20)

        rows = []
        for _, field in fields.iterrows():
            esuId = field["esu_id"]
            used = isTrue(field["corrnet__applicable"])
            result = {"esu_id": esuId, "window_key": key, "window_id": field["window_id"],
                      "item_id": itemId, "site": field["site"], "corrnet__applicable": used}
            for trait in ("lai", "laie", "fapar", "fcover"):
                result[trait] = field[trait]
            for arm in ARMS:
                source = arm
                if not used and arm == "corrnet":
                    source = "raw"
                elif not used and arm == "corrnet_dualres":
                    source = "dualres"
                try:
                    spectrum, _ = fieldSpectrum(field, window, image, stacks[source])
                except ValueError as error:
                    raise ValueError(f"ESU {esuId}, {itemId}, {arm}: {error}") from error
                predictions, _ = model.predict(spectrum[None, :], angles)
                for trait in TRAITS:
                    value = float(predictions[trait][0])
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite {arm}/{trait} prediction for ESU {esuId}")
                    result[f"{arm}__pred_{trait}"] = value
            rows.append(result)
        saveScene(scenePath, rows)
        results.extend(rows)
        print(f"  Saved {len(rows)} matchups", flush=True)

    output = out / "predictions.csv"
    temporary = out / "predictions.tmp"
    pd.DataFrame(results).to_csv(temporary, index=False)
    temporary.replace(output)
    print(f"Saved {len(results)} predictions to {output}", flush=True)


if __name__ == "__main__":
    main()
