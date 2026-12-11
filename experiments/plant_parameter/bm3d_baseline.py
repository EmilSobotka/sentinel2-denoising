"""BM3D baseline with the same noise estimate and validity mask as DualRes-BSN."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import distance_transform_edt

from infer import validity
from noise_est import estimateSigma


def denoiseBand(job):
    image, sigma = job
    if not np.isfinite(sigma) or sigma <= 0:
        return image
    import bm3d
    return np.asarray(bm3d.bm3d(image.astype(np.float64), sigma_psd=float(sigma),
                                profile="np"), dtype=np.float32)


def fillNearest(image, valid):
    if valid.all() or not valid.any():
        return image
    rows, cols = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return image[:, rows, cols]


def denoise(r10, r20, scl, workers=1):
    r10, r20 = np.asarray(r10, np.float32), np.asarray(r20, np.float32)
    valid10, valid20 = validity(r10, r20, scl, dilatePx=5)
    if not valid20.any():
        return r10.copy(), r20.copy()

    image10 = fillNearest(np.nan_to_num(r10, nan=0.0), valid10)
    image20 = fillNearest(np.nan_to_num(r20, nan=0.0), valid20)
    sigma10 = estimateSigma(image10, valid10)
    sigma20 = estimateSigma(image20, valid20)
    jobs = []
    for band in range(4):
        jobs.append((image10[band], sigma10[band]))
    for band in range(6):
        jobs.append((image20[band], sigma20[band]))
    if workers == 1:
        bands = [denoiseBand(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            bands = list(pool.map(denoiseBand, jobs))

    out10 = np.where(valid10[None], np.stack(bands[:4]), r10)
    out20 = np.where(valid20[None], np.stack(bands[4:]), r20)
    out10 = np.where(np.isfinite(out10), np.maximum(out10, 0), out10)
    out20 = np.where(np.isfinite(out20), np.maximum(out20, 0), out20)
    out10[~np.isfinite(r10)] = np.nan
    out20[~np.isfinite(r20)] = np.nan
    return out10.astype(np.float32), out20.astype(np.float32)
