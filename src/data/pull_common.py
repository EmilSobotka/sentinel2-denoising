import faulthandler
import json
import math
import multiprocessing
import os
import queue
import re
import signal
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"

BANDS = {  #band -> Earth Search asset key, native resolution (m)
    "B01": ("coastal", 60), "B02": ("blue", 10), "B03": ("green", 10), "B04": ("red", 10),
    "B05": ("rededge1", 20), "B06": ("rededge2", 20), "B07": ("rededge3", 20), "B08": ("nir", 10),
    "B8A": ("nir08", 20), "B09": ("nir09", 60), "B11": ("swir16", 20), "B12": ("swir22", 20),
}
BAND_ORDER = list(BANDS)
CLEAR_CLASSES = [4, 5, 6]
SNOW_CLASS = 11

GDAL_ENV = dict(  #fast remote COG reads with retries
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2",
    VSI_CACHE="TRUE", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
    GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="30",
    GDAL_HTTP_LOW_SPEED_TIME="60", GDAL_HTTP_LOW_SPEED_LIMIT="1000",  #abort stalled transfers
)

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def openClient(timeout=(30, 120)):  #timeout (connect, read) in s, so a hung request raises
    from pystac_client import Client
    try:
        return Client.open(STAC_URL, timeout=timeout)
    except TypeError:  #older pystac-client without timeout
        return Client.open(STAC_URL)


def haversineKm(lat1, lon1, lat2, lon2):  #great-circle distance, scalars or arrays
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dPhi = phi2 - phi1
    dLambda = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dPhi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dLambda / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def boxCornersLonLat(lat, lon, halfSizeM):  #corners of a +-halfSizeM square, small-area approximation
    dLat = halfSizeM / 111_320.0
    dLon = halfSizeM / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return [(lon - dLon, lat - dLat), (lon + dLon, lat - dLat), (lon + dLon, lat + dLat), (lon - dLon, lat + dLat)]


def pointInRing(x, y, ring):  #ray casting
    inside = False
    n = len(ring)
    for k in range(n):
        x1, y1 = ring[k][0], ring[k][1]
        x2, y2 = ring[(k + 1) % n][0], ring[(k + 1) % n][1]
        if (y1 > y) != (y2 > y):
            crossing = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing:
                inside = not inside
    return inside


def pointInPolygons(x, y, polygons):  #inside an outer ring and not in one of its holes
    for polygon in polygons:
        if not pointInRing(x, y, polygon[0]):
            continue
        inHole = False
        for hole in polygon[1:]:
            if pointInRing(x, y, hole):
                inHole = True
                break
        if not inHole:
            return True
    return False


def geometryContains(geom, points):  #all (lon, lat) points inside a GeoJSON Polygon / MultiPolygon
    if geom is None:
        return False
    if geom["type"] == "Polygon":
        polygons = [geom["coordinates"]]
    else:
        polygons = geom["coordinates"]

    for x, y in points:
        if not pointInPolygons(x, y, polygons):
            return False
    return True


def patchBounds(lat, lon, crs, halfSizeM):  #square patch in the tile's UTM, edges on multiples of 60 m
    from pyproj import Transformer
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    left = math.floor((x - halfSizeM) / 60) * 60
    bottom = math.floor((y - halfSizeM) / 60) * 60
    size = math.ceil(2 * halfSizeM / 60) * 60
    return left, bottom, left + size, bottom + size


def tileOf(item):
    tile = item.properties.get("grid:code", "").replace("MGRS-", "")
    return tile or item.id.split("_")[1]  #fallback: tile from the item id


def relativeOrbit(item):
    properties = item.properties
    if properties.get("sat:relative_orbit") is not None:
        return int(properties["sat:relative_orbit"])
    for value in properties.values():  #else look for _R123_ in any text property
        if isinstance(value, str):
            match = re.search(r"_R(\d{3})_", value)
            if match:
                return int(match.group(1))
    return None


def baseline(item):  #processing baseline, 0 if unknown
    try:
        return float(item.properties.get("s2:processing_baseline") or 0)
    except ValueError:
        return 0.0


def acquisitionTime(item):
    return item.datetime


def dedupAcquisitions(items):  #one item per (day, platform), newest baseline wins
    best = {}
    for item in items:
        key = (item.datetime.date(), item.properties.get("platform"))
        if key not in best or (baseline(item), item.id) > (baseline(best[key]), best[key].id):
            best[key] = item
    return sorted(best.values(), key=acquisitionTime)


def chooseTile(items, lat, lon, halfSizeM):  #tile with most dates whose footprint holds the whole patch
    corners = boxCornersLonLat(lat, lon, halfSizeM)
    full = []
    for item in items:
        if geometryContains(item.geometry, corners):
            full.append(item)
    if not full:
        return None, []

    counts = {}
    for item in full:
        counts[tileOf(item)] = counts.get(tileOf(item), 0) + 1
    tile = max(counts, key=counts.get)

    kept = []
    for item in full:
        if tileOf(item) == tile:
            kept.append(item)
    return tile, kept


def saveItems(items, path):
    dicts = []
    for item in items:
        dicts.append(item.to_dict())
    Path(path).write_text(json.dumps(dicts))


def loadItems(path):
    import pystac
    items = []
    for d in json.loads(Path(path).read_text()):
        items.append(pystac.Item.from_dict(d))
    return items


def getScaleOffset(item, assetKey, defaultScale):  #from raster:bands, offset 0 if missing
    rasterBands = item.assets[assetKey].extra_fields.get("raster:bands") or [{}]
    scale = rasterBands[0].get("scale")
    offset = rasterBands[0].get("offset")
    scale = float(scale) if scale is not None else defaultScale
    offset = float(offset) if offset is not None else 0.0
    return scale, offset


def openCrs(href):
    import rasterio
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        return src.crs


def readWindow(href, bounds, attempts=3):  #one band over the patch, native resolution, raw DN
    import rasterio
    from rasterio.windows import from_bounds
    for attempt in range(1, attempts + 1):
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
                win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
                inside = (win.col_off >= 0 and win.row_off >= 0 and win.col_off + win.width <= src.width
                          and win.row_off + win.height <= src.height)
                if inside:
                    return src.read(1, window=win)
                return src.read(1, window=win, boundless=True, fill_value=0)  #patch crosses the raster edge
        except rasterio.errors.RasterioIOError:
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)


def resizeNearest(a, shape):
    rows = (np.arange(shape[0]) * a.shape[0] / shape[0]).astype(int)
    cols = (np.arange(shape[1]) * a.shape[1] / shape[1]).astype(int)
    return a[np.ix_(rows, cols)]


def blockMeanDn(dn, f=2):  #10 m -> 20 m block mean, a block with DN 0 stays 0
    h = (dn.shape[0] // f) * f
    w = (dn.shape[1] // f) * f
    blocks = dn[:h, :w].astype(np.float32).reshape(h // f, f, w // f, f)
    out = np.rint(blocks.mean(axis=(1, 3)))
    out[(blocks == 0).any(axis=(1, 3))] = 0
    return out.astype(np.uint16)


def fetch(url, attempts=3, timeout=60):
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)


def circularMeanDeg(degrees):
    radians = np.radians(degrees)
    return np.degrees(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean()))


def viewAngles(item, timeout=60, attempts=3):  #mean view zenith, azimuth (deg) and where they came from
    properties = item.properties
    if properties.get("view:incidence_angle") is not None and properties.get("view:azimuth") is not None:
        return float(properties["view:incidence_angle"]), float(properties["view:azimuth"]), "stac"

    asset = item.assets.get("granule_metadata")  #else from MTD_TL.xml
    if asset is None:
        return float("nan"), float("nan"), "none"
    try:
        root = ET.fromstring(fetch(asset.href, attempts=attempts, timeout=timeout))
    except Exception:
        return float("nan"), float("nan"), "xml_failed"

    zeniths = []
    azimuths = []
    for element in root.iter():
        if not element.tag.endswith("Mean_Viewing_Incidence_Angle"):  #one per band
            continue
        zenith = None
        azimuth = None
        for child in element:
            if child.tag.endswith("ZENITH_ANGLE"):
                zenith = float(child.text)
            elif child.tag.endswith("AZIMUTH_ANGLE"):
                azimuth = float(child.text)
        if zenith is not None and azimuth is not None:
            zeniths.append(zenith)
            azimuths.append(azimuth)
    if not zeniths:
        return float("nan"), float("nan"), "xml_empty"

    meanAzimuth = round(float(circularMeanDeg(azimuths)), 4) % 360.0
    return float(np.mean(zeniths)), meanAzimuth, "xml"


def stacView(item):  #(zenith, azimuth) from STAC properties or None, no network
    properties = getattr(item, "properties", None) or {}
    if properties.get("view:incidence_angle") is not None and properties.get("view:azimuth") is not None:
        return float(properties["view:incidence_angle"]), float(properties["view:azimuth"])
    return None


def orbitViewHints(items):  #per (tile, orbit): median zenith, mean azimuth; same track -> same geometry
    groups = {}
    for item in items:
        view = stacView(item)
        if view is None:
            continue
        try:
            key = (tileOf(item), relativeOrbit(item))
        except Exception:
            continue
        groups.setdefault(key, []).append(view)

    out = {}
    for key, views in groups.items():
        zeniths = []
        azimuths = []
        for zenith, azimuth in views:
            zeniths.append(zenith)
            azimuths.append(azimuth)
        out[key] = (float(np.median(np.array(zeniths))), float(circularMeanDeg(azimuths) % 360.0))
    return out


def chunk(rows, k, n):  #chunk k of n, round robin so every chunk mixes strata
    return rows[k::n] if n > 1 else rows


LC_GROUPS = ["tree", "cropland", "grass_shrub", "bare", "built"]
CLIMATES = ["tropical", "arid", "temperate_boreal"]
DEFAULT_LC_SHARE = {"tree": 0.30, "cropland": 0.30, "grass_shrub": 0.20, "bare": 0.10, "built": 0.10}  #80 % vegetated


def parseShares(items):  #["tree=0.3", ...] -> normalised shares over LC_GROUPS
    if not items:
        shares = dict(DEFAULT_LC_SHARE)
    else:
        shares = {}
        for group in LC_GROUPS:
            shares[group] = 0.0
        for item in items:
            group, value = item.split("=")
            if group not in LC_GROUPS:
                raise SystemExit(f"unknown land-cover group {group!r}; use {LC_GROUPS}")
            shares[group] = float(value)

    total = sum(shares.values())
    normalised = {}
    for group, value in shares.items():
        normalised[group] = value / total
    return normalised


def largestRemainder(total, weights):  #integer split of total, leftovers to the largest remainders
    keys = list(weights)
    raw = []
    counts = []
    for key in keys:
        raw.append(total * weights[key])
        counts.append(int(math.floor(raw[-1])))

    def remainder(i):
        return raw[i] - counts[i]

    order = sorted(range(len(keys)), key=remainder, reverse=True)
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return dict(zip(keys, counts))


def stratumTargets(total, shares):  #locations per (land cover, climate), climates in equal thirds
    thirds = {}
    for climate in CLIMATES:
        thirds[climate] = 1 / 3

    out = {}
    for landCover, nLandCover in largestRemainder(total, shares).items():
        for climate, n in largestRemainder(nLandCover, thirds).items():
            out[(landCover, climate)] = n
    return out


TS_WINDOW_DAYS = 45
TS_MIN_NEIGHBOURS = 3


def timeSeriesKeep(days, window=TS_WINDOW_DAYS, minNeighbours=TS_MIN_NEIGHBOURS):  #returns keep, target masks
    t = np.asarray(days, float)
    d = t[:, None] - t[None, :]  #d[i, j] > 0: date j before date i
    close = (np.abs(d) <= window) & ~np.eye(len(t), dtype=bool)
    enough = close.sum(1) >= minNeighbours
    target = enough & (close & (d > 0)).any(1) & (close & (d < 0)).any(1)  #neighbours before and after
    keep = target | (close & target[None, :]).any(1)  #targets plus their context, not iterated on purpose
    return keep, target


def isolatedWorker(fn, key, args, resultQueue):
    if hasattr(signal, "SIGUSR1"):  #parent asks for a stack dump on time-out
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    try:
        result = fn(*args)
    except BaseException as e:
        result = {"_error": f"{type(e).__name__}: {str(e)[:200]}"}
    resultQueue.put((key, result))


def runIsolated(fn, jobs, workers, timeout, onResult):  #every job in its own process, killed after timeout s
    context = multiprocessing.get_context("fork" if hasattr(os, "fork") else "spawn")
    resultQueue = context.Queue()
    pending = list(jobs)
    running = {}  #key -> (process, start time)
    while pending or running:
        while pending and len(running) < workers:
            key, args = pending.pop(0)
            process = context.Process(target=isolatedWorker, args=(fn, key, args, resultQueue), daemon=True)
            process.start()
            running[key] = (process, time.time())

        try:
            key, result = resultQueue.get(timeout=1.0)
            if key in running:
                process, _ = running.pop(key)
                process.join(timeout=30)
                onResult(key, result)
            continue
        except queue.Empty:
            pass

        now = time.time()
        for key, (process, start) in list(running.items()):
            if now - start > timeout:
                if hasattr(signal, "SIGUSR1"):  #stack dump to the log first
                    try:
                        os.kill(process.pid, signal.SIGUSR1)
                        time.sleep(2)
                    except OSError:
                        pass
                process.terminate()
                process.join(timeout=10)
                running.pop(key)
                onResult(key, {"_timeout": round(now - start)})
            elif not process.is_alive() and process.exitcode not in (0, None):  #crashed without a result
                running.pop(key)
                onResult(key, {"_error": f"process exited with code {process.exitcode}"})