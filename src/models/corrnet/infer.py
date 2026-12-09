import numpy as np
import torch
import input_policy
from common import patchFeatures
from data import dateMetadata
from model import CorrNetV2


def loadModel(path, device="cpu"):
    #only load trusted checkpoints
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    input_policy.activate(checkpoint)

    model = CorrNetV2(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval(), checkpoint


def selectContext(t, validFrac, ok, ti, window, ctxMinValid=0.3, mode="balanced", maxCtx=6):
    #all usable dates in the window, nearest first
    near = []
    for i in range(len(t)):
        if i != ti and ok[i] and abs(t[i] - t[ti]) <= window:
            near.append(i)

    def distance(i):
        #days between date i and the target
        return abs(t[i] - t[ti])

    near.sort(key=distance)

    #only dates with enough valid pixels
    candidates = []
    for i in near:
        if validFrac[i] >= ctxMinValid:
            candidates.append(i)

    if mode != "balanced":
        return candidates[:maxCtx], near

    #split into dates before and after the target
    before = []
    after = []
    for i in candidates:
        if t[i] < t[ti]:
            before.append(i)
        elif t[i] > t[ti]:
            after.append(i)

    #take one from each side in turns until enough
    ctx = []
    while len(ctx) < maxCtx and (before or after):
        if before:
            ctx.append(before.pop(0))
        if after and len(ctx) < maxCtx:
            ctx.append(after.pop(0))

    return ctx, near


def buildInputs(ts, R, V, feats, ti, ctx, t, orbit):
    dates = [ti] + list(ctx)

    #median aerosol of context dates
    aotContext = ts["AOT_mean"].to_numpy(dtype=float)[list(ctx)]
    aotMedian = float(np.nanmedian(aotContext)) if np.isfinite(aotContext).any() else 0.0

    metadata = []
    reflectance = []
    validity = []
    for i in dates:
        sameOrbit = orbit[i] == orbit[ti]
        metadata.append(dateMetadata(ts.loc[i], t[ti], sameOrbit, aotMedian, feats[i]))
        reflectance.append(R[i])
        validity.append(V[i])

    metadata = np.stack(metadata).astype(np.float32)
    reflectance = np.nan_to_num(np.stack(reflectance), nan=0.0).astype(np.float32)
    validity = np.stack(validity).astype(np.float32)
    return reflectance, validity, metadata


@torch.no_grad()
def correct(model, reflectance, validity, metadata, device="cpu"): #corrrect one target
    device = torch.device(device)

    #add the batch dim
    x = torch.from_numpy(reflectance)[None].to(device)
    v = torch.from_numpy(validity)[None].to(device)
    meta = torch.from_numpy(metadata)[None].to(device)
    pad = torch.zeros(1, reflectance.shape[0], dtype=torch.bool, device=device)

    result = model(x, v, meta, pad)
    return {
        "x_hat": result["x_hat"][0].float().cpu().numpy(),
        "delta": result["delta"][0].float().cpu().numpy(),
        "c": result["c"][0].float().cpu().numpy(),
    }


def applySeries(ts, R, V, OK, model, cfg, device="cpu", ctxMinValid=0.3, targetClear=0.7,
                ctxMode="balanced", maxCtx=6, feats=None):
    t = ts["day"].to_numpy()
    orbit = ts["relative_orbit"].to_numpy()

    #patch features and share of valid pixels for every date
    if feats is None:
        feats = []
        for i in range(len(ts)):
            feats.append(patchFeatures(R[i], V[i]))

    validFrac = []
    for i in range(len(ts)):
        validFrac.append(V[i].mean())

    out = {}
    for ti in range(len(ts)):
        #skip targets that are not usable
        if not OK[ti] or ts.loc[ti, "patch_clear"] < targetClear:
            continue

        ctx, _ = selectContext(t, validFrac, OK, ti, cfg.window, ctxMinValid, ctxMode, maxCtx)
        if len(ctx) < cfg.min_ctx:
            continue

        reflectance, validity, metadata = buildInputs(ts, R, V, feats, ti, ctx, t, orbit)
        result = correct(model, reflectance, validity, metadata, device)

        corrected = result["x_hat"].copy()
        corrected[:, ~V[ti]] = np.nan
        out[ti] = {"x_hat": corrected, "c": result["c"], "ctx": ctx}

    return out
