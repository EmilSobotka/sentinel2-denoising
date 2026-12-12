import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src/data"))
import pull_common
import pull_locations
sys.path.insert(0, str(ROOT / "src/models/corrnet"))
from common import decodeNpz


def recordedValues(row, key):
    text = str(row.get(key, ""))
    if not text:
        raise ValueError(f"Recorded {key} missing for {row['item_id']}")
    values = np.asarray([float(value) for value in text.split(";")], dtype=np.float32)
    if values.shape != (12,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid recorded {key} for {row['item_id']}")
    return values


def checkAndCache(path, row, cache, expectedShape):
    #Reproduce the precision of the original reflectance reader for this date.
    with np.load(path, allow_pickle=False) as data:
        if data["SCL"].shape != expectedShape:
            raise ValueError(f"Unexpected block dimensions: {path}")
        for key in ("scale", "offset"):
            if not np.allclose(data[key], recordedValues(row, key), rtol=0, atol=1e-8):
                raise ValueError(f"The catalogue {key} changed for {row['item_id']}")
    reflPath = cache / f"{path.stem}.refl.npy"
    sclPath = cache / f"{path.stem}.scl.npy"
    precision = row.get("cache_precision")
    if precision not in ("float16", "float32"):
        raise ValueError(f"Recorded reflectance precision missing or unsupported: {row['item_id']}")
    if not reflPath.exists() or not sclPath.exists():
        refl, scl = decodeNpz(path)
        for destination, array in ((reflPath, refl.astype(precision)), (sclPath, scl.astype(np.uint8))):
            temporary = destination.with_name(destination.name + ".tmp.npy")
            np.save(temporary, array, allow_pickle=False)
            temporary.replace(destination)
    reflectance = np.load(reflPath, mmap_mode="r")
    classes = np.load(sclPath, mmap_mode="r")
    if reflectance.shape != (12, *expectedShape) or reflectance.dtype != np.dtype(precision) or classes.shape != expectedShape or classes.dtype != np.uint8:
        raise ValueError(f"Cached observation has unexpected shape or precision: {row['item_id']}")
    if row.get("cache_sha256"):
        checksum = hashlib.sha256()
        for cached, dtype in ((reflPath, np.float32), (sclPath, np.uint8)):
            array = np.ascontiguousarray(np.load(cached, allow_pickle=False), dtype=dtype)
            checksum.update(str(array.shape).encode())
            checksum.update(array.dtype.str.encode())
            checksum.update(array.tobytes())
        if checksum.hexdigest() != row["cache_sha256"]:
            raise ValueError(f"Downloaded image differs from the recorded cache: {row['item_id']}")


def downloadBlock(manifest, out):
    rows = manifest["observations"]
    ids = [row["item_id"] for row in rows]
    if manifest.get("version") != 1 or not ids or len(ids) != len(set(ids)):
        raise ValueError("Invalid recorded context block")
    site = manifest["site"]
    if site["target_item"] not in ids:
        raise ValueError("Target observation is missing from the recorded block")
    bounds = tuple(float(value) for value in site["bounds"])
    width = round((bounds[2] - bounds[0]) / 20)
    height = round((bounds[3] - bounds[1]) / 20)
    if width <= 0 or height <= 0:
        raise ValueError("Invalid block bounds")

    out.mkdir(parents=True, exist_ok=True)
    plan = out / "download_manifest.json"
    if plan.exists():
        if json.loads(plan.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing block belongs to a different context manifest")
    else:
        plan.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    dates, cache = out / "dates", out / "cache"
    dates.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    missing = []
    for row in rows:
        stem = f"{row['datetime'][:10]}_{row['item_id']}"
        if not (dates / f"{stem}.npz").is_file() or not (dates / f"{stem}.json").is_file():
            missing.append(row["item_id"])
    byId = {}
    if missing:
        print(f"Looking up {len(missing)} recorded observations", flush=True)
        client = pull_common.openClient()
        byId = {item.id: item for item in client.search(collections=[pull_common.COLLECTION], ids=missing).items()}
        unavailable = set(missing) - set(byId)
        if unavailable:
            raise ValueError(f"Recorded observations unavailable from catalogue: {sorted(unavailable)}")
    for i, row in enumerate(rows, 1):
        itemId = row["item_id"]
        stem = f"{row['datetime'][:10]}_{itemId}"
        path = dates / f"{stem}.npz"
        if itemId in byId:
            try:
                hint = (float(row["view_zenith"]), float(row["view_azimuth"]), "recorded")
            except (KeyError, TypeError, ValueError):
                hint = None
            pull_locations.pullDate(byId[itemId], bounds, dates, float(row["patch_clear"]), viewHint=hint)
        checkAndCache(path, row, cache, (height, width))
        print(f"  [{i}/{len(rows)}] {itemId}", flush=True)
    (out / "site.json").write_text(json.dumps(site, indent=2) + "\n", encoding="utf-8")
    with (out / "timeseries.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "done.json").write_text(json.dumps({"n_dates": len(rows)}) + "\n", encoding="utf-8")
    print(f"Downloaded {len(rows)} recorded observations to {out}", flush=True)


def readSelection(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    ids = [row["patch_id"] for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Selection must contain unique patch IDs")
    return set(ids)


def selectBlocks(manifest, ids):
    blocks, found = [], set()
    keys = set()
    with gzip.open(manifest, "rt", encoding="utf-8") as file:
        for line in file:
            block = json.loads(line)
            if block.get("version") != 1 or block["key"] in keys:
                raise ValueError("Invalid or duplicated context block")
            keys.add(block["key"])
            selected = {patch["patch_id"] for patch in block["site"]["patches"]} & ids
            if selected & found:
                raise ValueError("Some selected patches appear in more than one context block")
            if selected:
                blocks.append(block)
                found.update(selected)
    if found != ids:
        raise ValueError(f"Manifest is missing {len(ids - found)} selected patches: {sorted(ids - found)[:5]}")
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True, help="test_patches.csv from download_patches.py")
    parser.add_argument("--manifest", type=Path, default=HERE / "data/context_manifest.jsonl.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--list-only", action="store_true", help="Write the plan without downloading")
    args = parser.parse_args()
    if not args.manifest.is_file():
        raise FileNotFoundError(f"Recorded context manifest not found: {args.manifest}. "
                                "The observation lists must be exported before an exact download is possible.")
    ids = readSelection(args.selection)
    blocks = selectBlocks(args.manifest, ids)
    print(f"Selected {len(ids)} patches in {len(blocks)} recorded blocks", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    mapping = []
    for block in blocks:
        for patch in block["site"]["patches"]:
            if patch["patch_id"] in ids:
                mapping.append({"patch_id": patch["patch_id"], "block_key": block["key"],
                                "target_item": block["site"]["target_item"]})
    mapping.sort(key=lambda row: row["patch_id"])
    mapPath = args.out / "patches.csv"
    if mapPath.exists():
        with mapPath.open(newline="", encoding="utf-8") as file:
            if list(csv.DictReader(file)) != mapping:
                raise ValueError("Output folder contains a different selection")
    else:
        with mapPath.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["patch_id", "block_key", "target_item"])
            writer.writeheader()
            writer.writerows(mapping)
    for i, block in enumerate(blocks, 1):
        print(f"[{i}/{len(blocks)}] {block['block_id']}: {len(block['observations'])} observations", flush=True)
        if not args.list_only:
            downloadBlock(block, args.out / "blocks" / block["key"])


if __name__ == "__main__":
    main()
