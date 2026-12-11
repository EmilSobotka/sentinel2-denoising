import json
from pathlib import Path

import numpy as np
import pandas as pd

#bands per resolution
N10 = ["B02", "B03", "B04", "B08"]
N20 = ["B05", "B06", "B07", "B8A", "B11", "B12"]

#band order of CorrNet
CORR_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]

#band order of SL2P
SL2P_ORDER = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
SCL_FOOTPRINT_OK = (4, 5)  #vegetation and bare soil


def stemOf(datetime, itemId):
    #file name of a date without extension
    return f"{str(datetime)[:10]}_{itemId}"


class Window:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.windowId = self.dir.name
        self.site = json.loads((self.dir / "site.json").read_text())

        #all sorted
        self.ts = pd.read_csv(self.dir / "timeseries.csv").sort_values("datetime").reset_index(drop=True)
        self.byItem = {}
        for row in self.ts.itertuples():
            self.byItem[row.item_id] = row

        left, bottom, right, top = self.site["bounds"]
        self.left = float(left)
        self.bottom = float(bottom)
        self.right = float(right)
        self.top = float(top)
        self.crs = self.site["crs"]

    def row(self, itemId):
        return self.byItem[itemId]

    def stem(self, itemId):
        return stemOf(self.row(itemId).datetime, itemId)

    def npzPath(self, itemId):
        return self.dir / "dates" / f"{self.stem(itemId)}.npz"

    def n10Path(self, itemId):
        return self.dir / "dates" / f"{self.stem(itemId)}.n10.npz"

    def geometry(self, itemId):
        row = self.row(itemId)

        viewZenith = np.nan
        if np.isfinite(row.view_zenith):
            viewZenith = float(row.view_zenith)

        relativeAzimuth = np.nan
        if np.isfinite(row.view_azimuth):
            relativeAzimuth = abs(float(row.view_azimuth) - float(row.sun_azimuth))

        sunZenith = 90.0 - float(row.sun_elevation)
        return viewZenith, sunZenith, relativeAzimuth


def decode(dn, scale, offset, convention):
    if convention != "scale":
        raise ValueError("Only the harmonised scale convention is supported")
    reflectance = dn.astype(np.float32) * np.float32(scale)
    reflectance[dn == 0] = np.nan
    return reflectance


def decodeBands(npz, bands, convention):
    #decode the given bands of npz file with scale and offset stored in file
    order = []
    for band in npz["band_order"]:
        order.append(str(band))

    decoded = []
    for band in bands:
        i = order.index(band)
        decoded.append(decode(npz[band], float(npz["scale"][i]), float(npz["offset"][i]), convention))
    return np.stack(decoded)


class DateData:
    """One pulled date, decoded.

    r10 [4, 2H, 2W], r20 [6, H, W], scl [H, W].
    """

    def __init__(self, r10, r20, scl):
        self.r10 = r10
        self.r20 = r20
        self.scl = scl


def readDate(window, itemId, convention="scale"):
    with np.load(window.npzPath(itemId)) as z:
        scl = z["SCL"]
        r20 = decodeBands(z, N20, convention)

    with np.load(window.n10Path(itemId)) as n:
        r10 = decodeBands(n, N10, convention)

    #the 10 m grid must be exactly twice the 20 m grid
    H, W = scl.shape
    if r10.shape[1:] != (2 * H, 2 * W) or r20.shape[1:] != (H, W):
        raise ValueError(f"{window.windowId}/{itemId}: grid mismatch r10 {r10.shape}, r20 {r20.shape}, "
                         f"SCL {scl.shape}")
    return DateData(r10, r20, scl)


def to20(a10):
    C, H2, W2 = a10.shape
    blocks = a10[:, :H2 // 2 * 2, :W2 // 2 * 2].reshape(C, H2 // 2, 2, W2 // 2, 2)
    return blocks.mean(axis=(2, 4))


def bandsAt20(a10, a20):
    averaged10 = to20(a10)
    bands = {}
    for i, band in enumerate(N10):
        bands[band] = averaged10[i]
    for i, band in enumerate(N20):
        bands[band] = a20[i]
    return bands


def sl2pStack20(a10, a20):
    bands = bandsAt20(a10, a20)
    stack = []
    for band in SL2P_ORDER:
        stack.append(bands[band])
    return np.stack(stack)
