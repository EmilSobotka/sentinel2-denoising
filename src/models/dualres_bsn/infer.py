import numpy as np
import torch
from model import build
from noise_est import estimateSigma
from posterior import MODES, defaultGrid, denoiseNorm

CLEAR_SCL = (4, 5, 6)  #vegetation, not vegetated, water
CLOUDY_SCL = (3, 8, 9, 10) 
BANDS = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12"]
SIGMA_MODES = ("fixed", "estimate", "max")


def dilate(mask, px): #extend boolean mask by px pixels in all directions
    out = mask.copy()
    if px <= 0 or not mask.any():
        return out

    for _ in range(px):
        p = np.pad(out, 1)
        grown = p[1:-1, 1:-1].copy()
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                grown |= p[dy:dy + out.shape[0], dx:dx + out.shape[1]]
        out = grown
    return out


def validity(r10, r20, scl=None, dilatePx=5):
    H, W = r20.shape[1:]

    #all bands finite and above 0
    ok20 = np.isfinite(r20).all(0) & (np.nan_to_num(r20, nan=0.0) > 0).all(0)
    ok10 = np.isfinite(r10).all(0) & (np.nan_to_num(r10, nan=0.0) > 0).all(0)
    v20 = ok20 & ok10.reshape(H, 2, W, 2).all(axis=(1, 3)) #mask 20 and 10 m pixel

    #clear SCL class and not close to a cloud
    if scl is not None:
        scl = np.asarray(scl)
        nearCloud = dilate(np.isin(scl, CLOUDY_SCL), dilatePx)
        v20 &= np.isin(scl, CLEAR_SCL) & ~nearCloud

    v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1) & ok10
    return v10, v20


def noiseVarNorm(norm, noiseSigma, scale=1.0): #
    if list(norm["bands"]) != BANDS or list(noiseSigma["bands"]) != BANDS:
        raise ValueError("band problem")
    sigma = torch.tensor(noiseSigma["sigma"], dtype=torch.float32)
    std = torch.tensor(norm["std"], dtype=torch.float32)
    return (scale * sigma / std) ** 2


class DualResDenoiser:
    def __init__(self, net, mean, std, noiseVar, device="cpu", mode="posterior", sigmaMode="fixed", sigmaScale=1.0,
                 sigmaCalib=None, grid=8, radius=3, passBatch=16, seed=0, alpha=1.0, clipMin=0.0, dilatePx=5):
        if mode == "auto":
            mode = "posterior"

        self.net = net
        self.device = device
        self.mean = np.asarray(mean, np.float32)
        self.std = np.asarray(std, np.float32)
        self.noiseVar = noiseVar
        self.sigmaMode = sigmaMode
        self.sigmaScale = float(sigmaScale)
        self.sigmaCalib = np.ones(10) if sigmaCalib is None else np.asarray(sigmaCalib, np.float64)

        #blind prediction settings
        self.mode = mode
        self.grid = int(grid)
        self.radius = int(radius)
        self.passBatch = passBatch
        self.seed = seed

        #output settings
        self.alpha = float(alpha)  #1 = fully denoised, 0 = input
        self.clipMin = clipMin
        self.dilatePx = dilatePx

        self.mult20 = net.mult10 // 2  #the 20 m size is padded to a multiple of this
        self.lastInfo = {}  #filled by denoise

    @classmethod
    def fromCkpt(cls, path, device=None, mode="posterior", sigmaMode="auto", sigmaScale=1.0, grid=None, **kwargs):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        net = build(checkpoint.get("model_cfg", {}))
        net.load_state_dict(checkpoint["model"])
        net.eval().to(device)

        trainArgs = checkpoint.get("args", {})
        replace = trainArgs.get("replace", "copy")
        maskMode = trainArgs.get("mask_mode", "column")
        halo = trainArgs.get("halo", 0)
        if replace != "copy" or maskMode != "column" or halo:
            raise ValueError("old version used")

        norm = checkpoint["norm"]
        if list(norm["bands"]) != BANDS:
            raise ValueError("Unexpected band order in the checkpoint")
        noiseVar = noiseVarNorm(norm, checkpoint["noise_sigma"], sigmaScale)

        if sigmaMode in (None, "auto"):
            trainSigma = checkpoint.get("train_sigma", trainArgs.get("train_sigma", "fixed"))
            sigmaMode = "estimate" if trainSigma == "estimate" else "fixed"
        if grid is None:
            grid = defaultGrid(trainArgs.get("ratio", 0.01))

        kwargs.setdefault("sigmaCalib", checkpoint.get("sigma_calib"))
        kwargs.setdefault("radius", trainArgs.get("radius", 3) or 3)
        return cls(net, norm["mean"], norm["std"], noiseVar, device=device, mode=mode, sigmaMode=sigmaMode,
                   sigmaScale=sigmaScale, grid=grid, **kwargs)

    def imageNoiseVar(self, x10, x20, v10, v20):
        if self.sigmaMode == "fixed":
            return self.noiseVar

        #estimate from the image, calibrated per band
        estimate = np.concatenate([estimateSigma(x10, v10), estimateSigma(x20, v20)]) * self.sigmaCalib
        fixed = self.noiseVar.cpu().numpy() / self.sigmaScale ** 2
        variance = np.where(np.isfinite(estimate), estimate ** 2, fixed)
        if self.sigmaMode == "max":
            variance = np.maximum(variance, fixed) #used fixed val
        return torch.tensor(variance * self.sigmaScale ** 2, dtype=torch.float32)

    def toTensor(self, a):
        return torch.from_numpy(np.ascontiguousarray(a))[None].to(self.device)

    def denoise(self, r10, r20, scl=None):
        r10 = np.asarray(r10, np.float32)
        r20 = np.asarray(r20, np.float32)
        H, W = r20.shape[1:]
        if r10.shape[1:] != (2 * H, 2 * W):
            raise ValueError(f"10 m grid {r10.shape[1:]} is not twice the 20 m grid {(H, W)}")

        #invalid pixels set to 0
        v10, v20 = validity(r10, r20, scl, self.dilatePx)
        mean10 = self.mean[:4, None, None]
        mean20 = self.mean[4:, None, None]
        std10 = self.std[:4, None, None]
        std20 = self.std[4:, None, None]
        x10 = (np.nan_to_num(r10, nan=0.0) - mean10) / std10
        x20 = (np.nan_to_num(r20, nan=0.0) - mean20) / std20
        x10[:, ~v10] = 0.0
        x20[:, ~v20] = 0.0

        padH = -H % self.mult20 #padding
        padW = -W % self.mult20
        pad20 = ((0, padH), (0, padW))
        pad10 = ((0, 2 * padH), (0, 2 * padW))
        if self.mode == "direct":
            padMode = "reflect" if max(padH, padW) < min(H, W) else "edge"
            X10 = np.pad(x10, ((0, 0), *pad10), mode=padMode)
            X20 = np.pad(x20, ((0, 0), *pad20), mode=padMode)
            V10 = np.pad(v10, pad10, mode="edge")
            V20 = np.pad(v20, pad20, mode="edge")
        else:
            X10 = np.pad(x10, ((0, 0), *pad10))
            X20 = np.pad(x20, ((0, 0), *pad20))
            V10 = np.pad(v10, pad10)
            V20 = np.pad(v20, pad20)

        self.lastInfo = {"mode": self.mode}
        noiseVar = None
        if self.mode == "posterior":
            noiseVar = self.imageNoiseVar(x10, x20, v10, v20).to(self.device)
            self.lastInfo["sigmaNorm"] = noiseVar.sqrt().tolist()

        out10, out20, info = denoiseNorm(self.net, self.toTensor(X10), self.toTensor(X20), self.toTensor(V10),
                                         self.toTensor(V20), mode=self.mode, noiseVar=noiseVar, k=self.grid,
                                         radius=self.radius, seed=self.seed, passBatch=self.passBatch)
        self.lastInfo.update(info)

        #crop padding and go to reflectance
        y10 = out10[0].float().cpu().numpy()[:, :2 * H, :2 * W]
        y20 = out20[0].float().cpu().numpy()[:, :H, :W]
        d10 = y10 * std10 + mean10
        d20 = y20 * std20 + mean20

        if self.alpha != 1.0:
            d10 = (1 - self.alpha) * r10 + self.alpha * d10
            d20 = (1 - self.alpha) * r20 + self.alpha * d20
        if self.clipMin is not None:
            d10 = np.maximum(d10, self.clipMin)
            d20 = np.maximum(d20, self.clipMin)

        #invalid pixels keep the input
        d10 = np.where(v10[None], d10, r10).astype(np.float32)
        d20 = np.where(v20[None], d20, r20).astype(np.float32)
        return d10, d20
