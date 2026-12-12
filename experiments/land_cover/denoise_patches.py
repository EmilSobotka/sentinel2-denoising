import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

#Keep per-band filtering from starting a large number of native threads.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import torch

from experiment_utils import ARMS, BANDS, BANDS10, BANDS20, digest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src/models/dualres_bsn"))
sys.path.insert(0, str(ROOT / "experiments/plant_parameter"))
from infer import DualResDenoiser
import bm3d_baseline

def spatialDenoise(image, denoiser):
    #Work on native grids, then add only the 20 m change back to the 10 m grid
    index10 = [BANDS.index(band) for band in BANDS10]
    index20 = [BANDS.index(band) for band in BANDS20]
    r10 = image[index10]
    values20 = image[index20]
    r20 = values20.reshape(6, 60, 2, 60, 2).mean(axis=(2, 4))
    if denoiser == "bm3d":
        d10, d20 = bm3d_baseline.denoise(r10, r20, None, workers=1)
    else:
        d10, d20 = denoiser.denoise(r10, r20, scl=None)
    change20 = np.asarray(d20, np.float32) - r20
    change20[~np.isfinite(change20)] = 0
    output = image.copy()
    output[index10] = np.where(np.isfinite(r10), d10, r10)
    output[index20] = values20 + np.repeat(np.repeat(change20, 2, axis=1), 2, axis=2)
    output[~np.isfinite(image)] = np.nan
    return output


def applyMethods(raw, correction, mean, std, methods, model):
    result = {"raw": raw.astype(np.float32)}
    reflectance = (raw * std + mean) / 10000.0
    if correction is not None:
        result["corrected"] = correction.astype(np.float32)
    for arm in ("dualres", "bm3d", "combined"):
        if arm not in methods:
            continue
        source = (correction * std + mean) / 10000.0 if arm == "combined" else reflectance
        denoised = spatialDenoise(source, "bm3d" if arm == "bm3d" else model)
        #The paper saved the total change from raw as float16 before classification.
        delta = (denoised - reflectance).astype(np.float16).astype(np.float32)
        result[arm] = raw + delta * 10000.0 / std
    return {arm: result[arm] for arm in methods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True, help="Downloaded patch folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corrections", type=Path, default=HERE / "data/precomputed_corrnet")
    parser.add_argument("--methods", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    paths = sorted((args.batch / "patches").glob("*.npz"))
    if not paths:
        raise ValueError(f"No downloaded patches in {args.batch / 'patches'}")
    stats = json.loads((HERE / "data/normalisation.json").read_text())
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    needsCorrnet = "corrected" in args.methods or "combined" in args.methods
    code = [HERE / "denoise_patches.py", HERE / "experiment_utils.py", ROOT / "experiments/plant_parameter/bm3d_baseline.py",
            *sorted((ROOT / "src/models/dualres_bsn").glob("*.py"))]
    codeHash = hashlib.sha256("".join(digest(path) for path in code).encode()).hexdigest()
    checkpoint = ROOT / "models/dualres_bsn/dualres_c0_best.pt"
    settings = (",".join(args.methods), args.device, str(args.threads), np.__version__, torch.__version__, codeHash, digest(checkpoint),
                importlib.metadata.version("bm3d") if "bm3d" in args.methods else "")
    provenance = {}
    #Check the whole selection before starting expensive inference.
    for path in paths:
        correctionHash = ""
        if needsCorrnet:
            savedPath = args.corrections / path.name
            if not savedPath.is_file():
                raise FileNotFoundError(f"Missing precomputed CorrNet input: {savedPath}")
            correctionHash = digest(savedPath)
            with np.load(path, allow_pickle=False) as patch, np.load(savedPath, allow_pickle=False) as saved:
                if not np.allclose(patch["classifier_input"], saved["raw"], atol=2e-6, rtol=0):
                    raise ValueError(f"Raw input differs from the precomputed CorrNet input: {path.name}")
        provenance[path.name] = (digest(path), correctionHash, *settings)
        target = args.out / path.name
        if target.exists():
            with np.load(target, allow_pickle=False) as saved:
                if ("provenance" not in saved or tuple(saved["provenance"].tolist()) != provenance[path.name]
                        or not set(args.methods).issubset(saved.files)):
                    raise ValueError(f"Existing denoised input was produced with different settings: {target}")
    model = None
    if ("dualres" in args.methods or "combined" in args.methods) and any(
        not (args.out / path.name).exists() for path in paths
    ):
        model = DualResDenoiser.fromCkpt(checkpoint,
                                        device=args.device, sigmaMode="estimate", grid=8, passBatch=4)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(paths, 1):
        target = args.out / path.name
        if target.exists():
            print(f"[{i}/{len(paths)}] Reusing {path.stem}", flush=True)
            continue
        with np.load(path, allow_pickle=False) as patch:
            raw = patch["classifier_input"].astype(np.float32)
        correction, applied = None, False
        if needsCorrnet:
            savedPath = args.corrections / path.name
            if not savedPath.is_file():
                raise FileNotFoundError(f"Missing precomputed CorrNet input: {savedPath}")
            with np.load(savedPath, allow_pickle=False) as saved:
                if not np.allclose(raw, saved["raw"], atol=2e-6, rtol=0):
                    raise ValueError(f"Raw input differs from the precomputed CorrNet input: {path.name}")
                correction, applied = saved["corrected"].copy(), bool(saved["applied"])
        arrays = applyMethods(raw, correction, mean, std, args.methods, model)
        temporary = target.with_name(target.stem + ".tmp.npz")
        np.savez_compressed(temporary, **arrays, correction_enabled=applied,
                            provenance=np.asarray(provenance[path.name]))
        temporary.replace(target)
        print(f"[{i}/{len(paths)}] {path.stem}", flush=True)


if __name__ == "__main__":
    main()
