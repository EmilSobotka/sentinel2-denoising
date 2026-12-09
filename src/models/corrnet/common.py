import io
import zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

#band order used
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]

#band name to index
BI = {}
for index, band in enumerate(BANDS):
    BI[band] = index

#scene classification classes
SCL_CLEAR = (4, 5, 6)  
SCL_CLOUDLIKE = (3, 8, 9, 10)

#OmniCloudMask classes
OCM_THICK, OCM_THIN, OCM_SHADOW = 1, 2, 3
SCL_NEVER = (0, 1, 11)  
SCL_OCM_SENSOR_AND_SNOW = (1, 11)

def toGrid(a, shape):
    if a.shape == shape:
        return a
    rows = (np.arange(shape[0]) * a.shape[0] / shape[0]).astype(int)
    cols = (np.arange(shape[1]) * a.shape[1] / shape[1]).astype(int)
    return a[np.ix_(rows, cols)]


def dilate(mask, px): #extend cloud mask to neighbours
    if px <= 0 or not mask.any():
        return mask

    out = mask.copy()
    for _ in range(px):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]  #down
        grown[:-1, :] |= out[1:, :]  #up
        grown[:, 1:] |= out[:, :-1]  #right
        grown[:, :-1] |= out[:, 1:]  #left
        out = grown
    return out


def maskValid(refl, scl, dilatePx=6): #mask invalid pixels
    dataOk = np.isfinite(refl).all(0)
    nearCloud = dilate(np.isin(scl, SCL_CLOUDLIKE), dilatePx)
    valid = np.isin(scl, SCL_CLEAR) & dataOk & ~nearCloud
    refl[:, ~valid] = np.nan
    return refl, valid, scl


def snowFraction(refl, valid, ndsiThr=0.4, greenMin=0.1): #returns frac of snow pixels
    if not valid.any():
        return 0.0
    green = refl[BI["B03"]][valid]
    swir = refl[BI["B11"]][valid]
    ndsi = (green - swir) / np.maximum(green + swir, 1e-6)
    return float(((ndsi > ndsiThr) & (green > greenMin)).mean())


def patchFeatures(refl, valid):
    if valid.sum() < 50:
        return np.zeros(3, np.float32)

    blue = refl[BI["B02"]][valid]
    red = refl[BI["B04"]][valid]
    return np.array([
        np.percentile(blue, 2) / 0.05,
        np.percentile(red, 2) / 0.05,
        red.std() / max(red.mean(), 1e-4),
    ], np.float32)

def openNpz(npzPath):
    path = Path(npzPath)
    if path.exists():
        return np.load(path)

    zipPath = path.parent.parent / "dates.zip"
    if not zipPath.exists():
        raise FileNotFoundError(str(path))

    with zipfile.ZipFile(zipPath) as zf:
        try:
            data = zf.read(path.name)
        except KeyError:
            raise FileNotFoundError(f"{path.name} not found in {zipPath}") from None
    return np.load(io.BytesIO(data))


def decodeNpz(npzPath): #decode reflectance and SCL from the original npz
    z = openNpz(npzPath)
    bandOrder = list(z["band_order"])
    scl = z["SCL"]

    refl = np.empty((len(BANDS), *scl.shape), np.float32)
    for i, band in enumerate(BANDS):
        dn = toGrid(z[band], scl.shape)
        scale = float(z["scale"][bandOrder.index(band)])
        refl[i] = dn.astype(np.float32) * scale
        refl[i][dn == 0] = np.nan  #0 means no data
    return refl, scl


_STACKS = {}  #location folder 


def loadStack(locationFolder, maxOpen=64): #load the stacked cache of all dates for one location
    if locationFolder in _STACKS:
        return _STACKS[locationFolder]

    cache = Path(locationFolder) / "cache"
    reflFile = cache / "refl_stack.npy"
    sclFile = cache / "scl_stack.npy"
    flagsFile = cache / "flags.csv"
    if not (reflFile.exists() and sclFile.exists() and flagsFile.exists()):
        return None

    flags = pd.read_csv(flagsFile)
    if "row" not in flags or "stem" not in flags:
        return None

    #row in the stack
    rows = dict(zip(flags["stem"].astype(str), flags["row"].astype(int)))

    #keep only a limited number of locations open
    if len(_STACKS) >= maxOpen:
        _STACKS.pop(next(iter(_STACKS)))
    _STACKS[locationFolder] = (rows, np.load(reflFile, mmap_mode="r"), np.load(sclFile, mmap_mode="r"))
    return _STACKS[locationFolder]


def stackRead(npzPath): #read reflectance and SCL from stacked cache of dates for one location
    path = Path(npzPath)
    stack = loadStack(str(path.parent.parent))
    if stack is None:
        return None

    rows, reflStack, sclStack = stack
    row = rows.get(path.stem)
    if row is None:
        return None
    return np.array(reflStack[row], dtype=np.float32), np.array(sclStack[row])


def readRaw(npzPath): #read reflectance and SCL from the original npz or from the stacked cache
    path = Path(npzPath)
    cache = path.parent.parent / "cache"
    reflFile = cache / f"{path.stem}.refl.npy"
    sclFile = cache / f"{path.stem}.scl.npy"

    #single date cache
    if reflFile.exists() and sclFile.exists():
        try:
            return np.load(reflFile).astype(np.float32), np.load(sclFile)
        except (OSError, ValueError):
            pass  #file was removed while the cache got packed

    #stacked cache
    stacked = stackRead(path)
    if stacked is not None:
        return stacked
    return decodeNpz(path)


def loadDate(npzPath, dilatePx=6, role="reference"): #load a single date
    #imported here because input_policy imports from this file
    import input_policy

    if input_policy.enabled():
        return input_policy.load(npzPath, role, refBuffer=dilatePx)
    refl, scl = readRaw(npzPath)
    return maskValid(refl, scl, dilatePx)

def ocmFile(npzPath): 
    return Path(npzPath).parent.parent / "cache" / "ocm.npz"


@lru_cache(maxsize=64)
def openOcm(path):
    return np.load(path)


def ocmRead(npzPath): #read the OmniCloudMask from stacked cache of dates for one location
    path = ocmFile(npzPath)
    if not path.exists():
        return None

    z = openOcm(str(path))
    key = f"m_{Path(npzPath).stem}"
    if key not in z.files:
        return None
    return np.array(z[key])


def ocmRoleMasks(refl, scl, ocm, refBuffer=6, thickBuffer=6, shadowBuffer=2, useSclQuality=True):
    base = np.isfinite(refl).all(0)
    if useSclQuality:
        base &= ~np.isin(scl, SCL_NEVER)
    else:
        base &= ~np.isin(scl, SCL_OCM_SENSOR_AND_SNOW)

    thick = ocm == OCM_THICK
    thin = ocm == OCM_THIN
    shadow = ocm == OCM_SHADOW

    ref = base & ~dilate(thick | thin | shadow, refBuffer)
    thickWide = dilate(thick, thickBuffer)
    loss = base & ~thickWide & ~dilate(shadow, shadowBuffer)
    return ref, loss, float(thickWide.mean()), float(shadow.mean()), float(thin.mean())
