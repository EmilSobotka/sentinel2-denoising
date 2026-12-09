import torch
from masking import columnValid, gridSites, hideColumns

MODES = ("direct", "blind", "posterior")


def repeatBatch(t, times):
    #[B, ...] -> [times * B, ...]
    return t.repeat(times, *([1] * (t.dim() - 1)))


@torch.no_grad()
def blindPredict(net, x10, x20, v10, v20, k=8, radius=3, seed=0, passBatch=16): 
    B = x20.shape[0]
    generator = torch.Generator(device=x20.device).manual_seed(seed)
    mean10 = torch.zeros_like(x10)
    mean20 = torch.zeros_like(x20)
    logVar10 = torch.zeros_like(x10)
    logVar20 = torch.zeros_like(x20)
    cover10 = torch.zeros_like(v10)
    cover20 = torch.zeros_like(v20)
    fallbacks = 0

    offsets = []
    for oy in range(k):
        for ox in range(k):
            offsets.append((oy, ox))

    for start in range(0, len(offsets), passBatch):
        chunk = offsets[start:start + passBatch]
        P = len(chunk)
        siteList = []
        for oy, ox in chunk:
            siteList.append(gridSites(v10, v20, k, oy, ox))
        sites = torch.cat(siteList)

        V10 = repeatBatch(v10, P)
        V20 = repeatBatch(v20, P)
        X10, X20, hidden10, hidden20, missing = hideColumns(
            repeatBatch(x10, P), repeatBatch(x20, P), V10, V20, sites, radius=radius, generator=generator)
        fallbacks += missing

        out = net(X10, X20, V10, V20)

        #keep the prediction only where the pixel was hidden
        keep10 = hidden10.reshape(P, B, 1, *x10.shape[-2:]).to(x10.dtype)
        keep20 = hidden20.reshape(P, B, 1, *x20.shape[-2:]).to(x20.dtype)
        mean10 += (out[0].float().reshape(P, B, *x10.shape[1:]) * keep10).sum(0)
        mean20 += (out[1].float().reshape(P, B, *x20.shape[1:]) * keep20).sum(0)
        logVar10 += (out[2].float().reshape(P, B, *x10.shape[1:]) * keep10).sum(0)
        logVar20 += (out[3].float().reshape(P, B, *x20.shape[1:]) * keep20).sum(0)
        cover10 |= hidden10.reshape(P, B, *x10.shape[-2:]).any(0)
        cover20 |= hidden20.reshape(P, B, *x20.shape[-2:]).any(0)

    return {"mean10": mean10, "mean20": mean20, "logVar10": logVar10, "logVar20": logVar20,
            "cover10": cover10, "cover20": cover20, "fallbacks": fallbacks}


def fuse(x, mean, logVar, noiseVar): 
    s2 = logVar.exp()
    n2 = noiseVar.to(x.device, x.dtype)
    if n2.dim() == 1:
        n2 = n2[None, :, None, None]
    else:
        n2 = n2[:, :, None, None]
    w = s2 / (s2 + n2)
    return w * x + (1 - w) * mean, w


def meanWeightPerBand(w, cover):
    cover = cover.expand_as(w)
    weights = []
    for band in range(w.shape[1]):
        if cover.any():
            weights.append(float(w[:, band][cover[:, band]].mean()))
        else:
            weights.append(float("nan"))
    return weights


@torch.no_grad()
def denoiseNorm(net, x10, x20, v10, v20, mode="posterior", noiseVar=None, k=8, radius=3, seed=0, passBatch=16):
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")

    if mode == "direct":
        out = net(x10, x20, v10, v20)
        return out[0].float(), out[1].float(), {}

    blind = blindPredict(net, x10, x20, v10, v20, k=k, radius=radius, seed=seed, passBatch=passBatch)
    cover10 = blind["cover10"][:, None]
    cover20 = blind["cover20"][:, None]
    validColumns = columnValid(v10, v20).sum().clamp(min=1)
    info = {"cover": float(blind["cover20"].sum() / validColumns), "fallbacks": blind["fallbacks"]}

    if mode == "blind":
        y10 = torch.where(cover10, blind["mean10"], x10)
        y20 = torch.where(cover20, blind["mean20"], x20)
        return y10, y20, info

    if noiseVar is None:
        raise ValueError("mode 'posterior' needs the noise variance")
    post10, w10 = fuse(x10, blind["mean10"], blind["logVar10"], noiseVar[..., :4])
    post20, w20 = fuse(x20, blind["mean20"], blind["logVar20"], noiseVar[..., 4:])
    info["w10"] = meanWeightPerBand(w10, cover10)
    info["w20"] = meanWeightPerBand(w20, cover20)
    return torch.where(cover10, post10, x10), torch.where(cover20, post20, x20), info


def defaultGrid(ratio):
    if not ratio or abs(ratio - 0.01) < 1e-9:
        return 8
    return max(3, int(round(ratio ** -0.5)))
