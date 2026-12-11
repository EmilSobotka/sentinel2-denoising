import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent)] 

from pull_common import (BAND_ORDER, BANDS, CLEAR_CLASSES, blockMeanDn, chunk, getScaleOffset, loadItems,
                         readWindow, relativeOrbit, resizeNearest, runIsolated, tileOf, viewAngles)

BAND_WORKERS = 8  #parallel file reads per date, set by --band_workers
POOL = None  #band-read threads, kept so HTTP connections are reused


def bandPool():
    global POOL
    if POOL is None or POOL._max_workers != BAND_WORKERS:
        POOL = ThreadPoolExecutor(max_workers=BAND_WORKERS)
    return POOL


def clearStats(values):  #mean and std, NaN if empty
    if values.size == 0:
        return np.nan, np.nan
    return float(values.mean()), float(values.std())


def joinNumbers(values):  #"0.0001;0.0002;..."
    texts = []
    for value in values:
        texts.append(f"{value:g}")
    return ";".join(texts)


def pullDate(item, bounds, outDates, clearFrac, viewHint=None, viewTimeout=60, viewAttempts=3):
    stem = f"{item.datetime.strftime('%Y-%m-%d')}_{item.id}"
    npzPath = outDates / f"{stem}.npz"
    jsonPath = outDates / f"{stem}.json"
    if npzPath.exists() and jsonPath.exists():
        return json.loads(jsonPath.read_text()) | {"_skipped": True}

    properties = item.properties
    row = {
        "datetime": item.datetime.strftime("%Y-%m-%dT%H:%M:%S"),
        "item_id": item.id,
        "platform": properties.get("platform"),
        "tile": tileOf(item),
        "relative_orbit": relativeOrbit(item),
        "sun_elevation": properties.get("view:sun_elevation"),
        "sun_azimuth": properties.get("view:sun_azimuth"),
        "tile_cloud": properties.get("eo:cloud_cover"),
        "baseline": properties.get("s2:processing_baseline"),
        "patch_clear": clearFrac,
    }

    keys = ["scl"]
    for band in BAND_ORDER:
        keys.append(BANDS[band][0])
    for key in ("aot", "wvp"):
        if key in item.assets:
            keys.append(key)

    pool = bandPool()
    futures = {}
    for key in keys:  #all files at once, each read is mostly waiting for the server
        futures[key] = pool.submit(readWindow, item.assets[key].href, bounds)

    stacAngles = properties.get("view:incidence_angle") is not None and properties.get("view:azimuth") is not None
    viewFuture = None
    if viewHint is None or stacAngles:  #hint only replaces the granule XML
        viewFuture = pool.submit(viewAngles, item, viewTimeout, viewAttempts)

    raw = {}
    for key, future in futures.items():
        raw[key] = future.result()
    if viewFuture is not None:
        viewZenith, viewAzimuth, viewSource = viewFuture.result()
    else:
        viewZenith, viewAzimuth, viewSource = viewHint

    scl = raw["scl"].astype(np.uint8)  #20 m
    arrays = {"SCL": scl}
    scales = []
    offsets = []
    for band in BAND_ORDER:
        key, resolution = BANDS[band]
        dn = raw[key]
        if resolution == 10:
            dn = blockMeanDn(dn, 2)  #to 20 m
        arrays[band] = dn.astype(np.uint16)
        scale, offset = getScaleOffset(item, key, 1e-4)
        scales.append(scale)
        offsets.append(offset)

        reflectance = dn.astype(np.float32) * scale
        clear = np.isin(resizeNearest(scl, dn.shape), CLEAR_CLASSES) & (dn > 0)
        row[f"{band}_mean"], row[f"{band}_std"] = clearStats(reflectance[clear])
        if band == "B04":  #dark pixel floor, for the offset check
            row["B04_p01"] = float(np.percentile(reflectance[clear], 1)) if clear.any() else np.nan

    if arrays["B05"].shape != scl.shape or arrays["B02"].shape != scl.shape:
        raise RuntimeError(f"grid mismatch: SCL {scl.shape}, B05 {arrays['B05'].shape}, B02 {arrays['B02'].shape}")

    for name, key in (("AOT", "aot"), ("WVP", "wvp")):  #aerosol and water vapour over clear pixels
        if key not in raw:
            row[f"{name}_mean"] = np.nan
            row[f"{name}_std"] = np.nan
            continue
        dn = raw[key].astype(np.float32)
        scale, _ = getScaleOffset(item, key, 1e-3)
        clear = np.isin(resizeNearest(scl, dn.shape), CLEAR_CLASSES)
        row[f"{name}_mean"], row[f"{name}_std"] = clearStats(dn[clear] * scale)

    row["view_zenith"] = viewZenith
    row["view_azimuth"] = viewAzimuth
    row["view_source"] = viewSource
    row["scale"] = joinNumbers(scales)
    row["offset"] = joinNumbers(offsets)

    resolutions = []
    for band in BAND_ORDER:
        resolutions.append(20 if BANDS[band][1] <= 20 else 60)
    np.savez_compressed(npzPath, **arrays, scale=np.array(scales, np.float32), offset=np.array(offsets, np.float32),
                        band_order=np.array(BAND_ORDER), res_m=np.array(resolutions))
    jsonPath.write_text(json.dumps(row))
    return row


def pullLocation(loc, args):
    locDir = Path(args.out) / loc["loc_id"]
    if (locDir / "done.json").exists() and not args.force:
        old = json.loads((locDir / "done.json").read_text())
        if abs(old.get("lat", 1e9) - loc["lat"]) > 1e-6 or abs(old.get("lon", 1e9) - loc["lon"]) > 1e-6:
            raise RuntimeError(f"{locDir} belongs to a different location list (same loc_id, other coordinates): "
                               f"use an empty --out folder for a new selection")
        return old | {"skipped": True}

    start = time.time()
    scanDir = Path(args.scan) / loc["loc_id"]
    summary = json.loads((scanDir / "summary.json").read_text())
    scan = pd.read_csv(scanDir / "scan.csv")

    usable = set()
    if (scanDir / "keep.txt").exists():  #from scan_locations.py --select
        for itemId in (scanDir / "keep.txt").read_text().split():
            usable.add(itemId)
    else:
        sclFailed = scan["error"].astype(str).str.startswith("scl")  #AOT-only failures don't matter
        usable = set(scan.loc[(scan["clear_frac"] >= args.min_clear) & ~sclFailed, "item_id"])
    clearOf = dict(zip(scan["item_id"], scan["clear_frac"]))

    items = []
    for item in loadItems(scanDir / "items.json"):
        if item.id in usable:
            items.append(item)

    (locDir / "dates").mkdir(parents=True, exist_ok=True)
    if (scanDir / "targets.txt").exists():  #trainable target dates
        (locDir / "targets.txt").write_text((scanDir / "targets.txt").read_text())
    bounds = tuple(summary["bounds"])

    rows = []
    errors = []
    with ThreadPoolExecutor(max_workers=args.scene_workers) as pool:
        futures = {}
        for item in items:
            futures[pool.submit(pullDate, item, bounds, locDir / "dates", clearOf[item.id])] = item.id
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as e:
                errors.append(f"{futures[future]}: {str(e)[:100]}")
    for row in rows:
        row.pop("_skipped", None)

    ts = pd.DataFrame(rows).sort_values("datetime") if rows else pd.DataFrame()
    if len(ts):
        ts.to_csv(locDir / "timeseries.csv", index=False)

    warning = ""
    if len(ts) and "B04_p01" in ts:  #a wrong 0.1 offset shifts the darkest pixels by 0.1
        floor = float(np.nanmedian(ts["B04_p01"]))
        if (floor > 0.1 and loc.get("lc") not in ("bare", "built")) or ts["B04_mean"].min() < -0.005:
            warning = f"B04 darkest pixels {floor:.3f}, min patch mean {ts['B04_mean'].min():.3f}: check scale/offset"

    result = {
        "loc_id": loc["loc_id"], "lat": loc["lat"], "lon": loc["lon"], "stratum": loc["stratum"], "split": loc["split"],
        "n_wanted": len(items), "n_dates": len(ts), "n_errors": len(errors), "errors": errors[:5], "warning": warning,
        "seconds": round(time.time() - start, 1),
    }
    if not errors:
        (locDir / "done.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    global BAND_WORKERS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selected", required=True, help="selected.csv from scan_locations.py --select")
    parser.add_argument("--scan", default="corrnet_scan", help="scan folder (items.json, scan.csv, summary.json)")
    parser.add_argument("--out", default="corrnet_data")
    parser.add_argument("--min_clear", type=float, default=0.7, help="only used if keep.txt is missing")
    parser.add_argument("--loc_workers", type=int, default=2, help="locations pulled at once (one process each)")
    parser.add_argument("--loc_timeout", type=float, default=1800,
                        help="seconds after which a location's process is killed (stack dump in the log)")
    parser.add_argument("--scene_workers", type=int, default=8, help="dates of one location pulled at once")
    parser.add_argument("--band_workers", type=int, default=8, help="files of one date read at once")
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--n_chunks", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="revisit locations that have done.json")
    args = parser.parse_args()

    BAND_WORKERS = args.band_workers
    locations = pd.read_csv(args.selected).to_dict("records")
    mine = chunk(locations, args.chunk, args.n_chunks)
    (Path(args.out) / "manifest").mkdir(parents=True, exist_ok=True)
    print(f"[pull] chunk {args.chunk}/{args.n_chunks}: {len(mine)} locations")
    start = time.time()
    log = []
    byId = {}
    for loc in mine:
        byId[loc["loc_id"]] = loc

    def onDone(key, result):
        if "_timeout" in result or "_error" in result:  #process killed or crashed
            if "_timeout" in result:
                why = f"TIMEOUT after {result['_timeout']} s"
            else:
                why = f"FAILED: {result['_error']}"
            why += " (dates already on disk are kept; retried on the next submission)"
            result = {"loc_id": key, "stratum": byId[key]["stratum"], "split": byId[key]["split"], "n_dates": 0,
                      "n_errors": 1, "errors": [why], "seconds": 0}
        log.append(result)

        line = f"  [{len(log)}/{len(mine)}] {result['loc_id']} {result.get('stratum', '')[:24]:24s} "
        line += f"dates {result['n_dates']}/{result.get('n_wanted', '-')}  "
        line += f"errors {result['n_errors']}  {result['seconds']} s"
        if result.get("skipped"):
            line += "  (done before)"
        if result.get("warning"):
            line += f"  [warn] {result['warning']}"
        if result.get("errors"):
            line += f"  first error: {result['errors'][0]}"
        print(line, flush=True)

    jobs = []
    for loc in mine:
        jobs.append((loc["loc_id"], (loc, args)))
    runIsolated(pullLocation, jobs, args.loc_workers, args.loc_timeout, onDone)
    pd.DataFrame(log).to_csv(Path(args.out) / "manifest" / f"manifest_chunk{args.chunk:03d}.csv", index=False)

    nDates = 0
    nFailed = 0
    for result in log:
        nDates += result["n_dates"]
        if result["n_errors"]:
            nFailed += 1
    print(f"[done] chunk {args.chunk}: {nDates} dates at {len(log)} locations in {time.time() - start:.0f} s; "
          f"{nFailed} locations with errors (rerun the same command to retry them)")


if __name__ == "__main__":
    main()