"""Apply CorrNet to a prepared 96-by-96 temporal window around one reBEN patch."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src/models/corrnet"))
from common import loadDate, patchFeatures, snowFraction
from data import Location, SampleConfig
from infer import buildInputs, correct, loadModel, selectContext

PAPER_BANDS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]


def alignment(raw, crop):
    #Compare red-band spatial structure, allowing a two-pixel search at 20 m.
    image = raw[2].reshape(60, 2, 60, 2).mean(axis=(1, 3))
    best = (0, 0, -np.inf)
    zero = np.nan
    for row in range(-2, 3):
        for col in range(-2, 3):
            target = crop[2, 2 + row:62 + row, 2 + col:62 + col]
            valid = np.isfinite(image) & np.isfinite(target)
            if valid.sum() < 100:
                continue
            a, b = image[valid] - image[valid].mean(), target[valid] - target[valid].mean()
            denominator = np.sqrt((a * a).sum() * (b * b).sum())
            score = float((a * b).sum() / denominator) if denominator > 0 else np.nan
            if row == 0 and col == 0:
                zero = score
            if np.isfinite(score) and score > best[2]:
                best = (row, col, score)
    return bool(np.isfinite(zero) and best[:2] == (0, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Downloaded reBEN patch .npz")
    parser.add_argument("--window", type=Path, required=True, help="Prepared temporal window with dates and metadata")
    parser.add_argument("--item", required=True, help="Target Sentinel-2 item ID in the window")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for precomputed inputs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    #Locate the patch within the original block, or use a centred 96x96 window.
    with np.load(args.input, allow_pickle=False) as patch:
        raw = patch["classifier_input"].astype(np.float32)
    stats = json.loads((HERE / "data/normalisation.json").read_text())
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    reflectance = (raw * std + mean) / 10000.0
    location = Location(args.window, {})
    sitePath = args.window / "site.json"
    site = json.loads(sitePath.read_text(encoding="utf-8")) if sitePath.is_file() else {}
    patches = [p for p in site.get("patches", []) if str(p["patch_id"]) == args.input.stem]
    if site.get("patches") and len(patches) != 1:
        raise ValueError(f"Patch not uniquely recorded in context block: {args.input.stem}")
    row, col = (int(patches[0]["r0"]), int(patches[0]["c0"])) if patches else (18, 18)
    if row < 18 or col < 18:
        raise ValueError("The context block does not include the full patch margin")
    ts = location.ts
    found = np.flatnonzero(ts["item_id"].astype(str).to_numpy() == args.item)
    if len(found) != 1:
        raise ValueError(f"Expected one target item {args.item} in the window")
    target = int(found[0])
    model, checkpoint = loadModel(ROOT / "models/corrnet/corrnet_fine80_best.pt", args.device)
    cfg = SampleConfig.fromDict(checkpoint.get("sample_cfg", {}))
    images, masks, scls = [], [], []
    for i, path in enumerate(ts["npz"]):
        image, mask, scl = loadDate(path, cfg.dilate_px, role="target" if i == target else "context")
        if image.shape[0] != 12 or mask.shape != image.shape[1:] or row + 78 > mask.shape[0] or col + 78 > mask.shape[1]:
            raise ValueError("Context image does not cover the full 96x96 patch window")
        #Mask and dilation were calculated over the whole block before this crop.
        image = image[:, row - 18:row + 78, col - 18:col + 78]
        mask = mask[row - 18:row + 78, col - 18:col + 78]
        scl = scl[row - 18:row + 78, col - 18:col + 78]
        images.append(image)
        masks.append(mask)
        scls.append(scl)
    usable = [mask.mean() >= cfg.min_valid and snowFraction(image, mask) <= 0.1
              for image, mask in zip(images, masks)]
    clear = np.isin(scls[target], (4, 5, 6)).mean()
    days, orbit = ts["day"].to_numpy(), ts["relative_orbit"].to_numpy()
    context, _ = selectContext(days, [mask.mean() for mask in masks], usable, target,
                               cfg.window, ctxMinValid=0.3, mode="balanced", maxCtx=6)
    crop = images[target][PAPER_BANDS, 16:80, 16:80].astype(np.float16).astype(np.float32)
    aligned = alignment(reflectance, crop)
    eligible = bool(usable[target] and clear >= 0.7 and len(context) >= cfg.min_ctx)
    contextDays = ";".join(f"{days[i] - days[target]:+.0f}" for i in sorted(context, key=lambda i: days[i]))
    modelApplied = False
    result = None
    if eligible:
        features = [patchFeatures(image, mask) for image, mask in zip(images, masks)]
        imagesIn, masksIn, metadata = buildInputs(ts, images, masks, features, target, context, days, orbit)
        result = correct(model, imagesIn, masksIn, metadata, args.device)
        modelApplied = bool(np.isfinite(result["c"]).all())
    if patches:
        expected = patches[0]
        if "model_applied" in expected and modelApplied != expected["model_applied"]:
            raise ValueError("CorrNet applicability differs from the recorded model status")
        if "context_days" in expected and contextDays != expected["context_days"]:
            raise ValueError(f"Selected context differs from recorded context: {contextDays} vs {expected['context_days']}")
    applied = bool(modelApplied and aligned)
    corrected = raw.copy()
    if applied:
        cells = torch.from_numpy(result["c"].astype(np.float32))
        field = torch.einsum("khw,kc->chw", cells, model.S.detach().cpu().float())[None]
        delta = F.interpolate(field, size=(192, 192), mode="bilinear", align_corners=False)[0]
        delta = delta[PAPER_BANDS, 36:156, 36:156].numpy()
        valid = np.isfinite(crop[:, 2:62, 2:62]).all(axis=0)
        valid = np.repeat(np.repeat(valid, 2, axis=0), 2, axis=1)
        corrected = raw - delta * valid[None] * 10000.0 / std
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / args.input.name
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    np.savez_compressed(output, raw=raw, corrected=corrected, applied=applied,
                        target=args.item, context=np.asarray(ts.loc[context, "item_id"].tolist(), dtype=str),
                        context_days=contextDays, model_applied=modelApplied)
    print(f"CorrNet applied: {applied}; aligned: {aligned}; context dates: {len(context)}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
