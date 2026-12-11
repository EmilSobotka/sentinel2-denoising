"""Create the CorrNet correction for one downloaded Sentinel-2 observation."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/models/corrnet"))
from common import loadDate, patchFeatures, snowFraction
from data import Location, SampleConfig
from infer import buildInputs, correct, loadModel, selectContext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=Path, required=True)
    parser.add_argument("--item", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model, checkpoint = loadModel(ROOT / "models/corrnet/corrnet_fine80_best.pt", args.device)
    config = SampleConfig.fromDict(checkpoint.get("sample_cfg", {}))
    if config.input_policy != "legacy":
        raise ValueError("The experiment requires the original CorrNet input policy")
    location = Location(args.window, {})
    ts = location.ts
    targetRows = np.flatnonzero(ts["item_id"].to_numpy() == args.item)
    if len(targetRows) != 1:
        raise ValueError(f"Expected one target observation: {args.item}")
    target = int(targetRows[0])

    #Load candidate dates and check their validity before cropping.
    images, masks, usable = [], [], []
    snowMax = checkpoint.get("sample_cfg", {}).get("snow_max", 0.1)
    for path in ts["npz"]:
        image, valid, _ = loadDate(path, config.dilate_px, role="target")
        images.append(image)
        masks.append(valid)
        usable.append(valid.mean() >= config.min_valid and snowFraction(image, valid) <= snowMax)
    height, width = masks[0].shape
    cropH, cropW = height // 12 * 12, width // 12 * 12
    row, col = (height - cropH) // 2, (width - cropW) // 2
    images = [image[:, row:row + cropH, col:col + cropW] for image in images]
    masks = [valid[row:row + cropH, col:col + cropW] for valid in masks]
    days = ts["day"].to_numpy()
    orbit = ts["relative_orbit"].to_numpy()
    context, _ = selectContext(days, [mask.mean() for mask in masks], usable, target,
                               config.window, ctxMinValid=0.3, mode="balanced", maxCtx=6)
    if not usable[target] or len(context) < config.min_ctx or float(ts.loc[target, "patch_clear"]) < 0.7:
        raise ValueError(f"CorrNet input does not meet the experiment's criteria: {args.item}")
    features = [patchFeatures(image, valid) for image, valid in zip(images, masks)]
    reflectance, validity, metadata = buildInputs(ts, images, masks, features,
                                                   target, context, days, orbit)
    result = correct(model, reflectance, validity, metadata, args.device)

    #The paper interpolated the broad correction separately onto both native grids.
    cells = torch.from_numpy(result["c"].astype(np.float32))
    spectra = model.S.detach().cpu().float()
    field = torch.einsum("khw,kc->chw", cells, spectra)[None]
    delta10 = F.interpolate(field, size=(2 * cropH, 2 * cropW), mode="bilinear", align_corners=False)[0].numpy()
    delta20 = F.interpolate(field, size=(cropH, cropW), mode="bilinear", align_corners=False)[0].numpy()
    full10 = np.full((12, 2 * height, 2 * width), np.nan, np.float32)
    full20 = np.full((12, height, width), np.nan, np.float32)
    full10[:, 2 * row:2 * (row + cropH), 2 * col:2 * (col + cropW)] = delta10
    full20[:, row:row + cropH, col:col + cropW] = delta20
    contextIds = ts.loc[context, "item_id"].astype(str).to_numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, delta10=full10, delta20=full20, context=contextIds)
    print(f"CorrNet: {len(context)} context dates", flush=True)


if __name__ == "__main__":
    main()
