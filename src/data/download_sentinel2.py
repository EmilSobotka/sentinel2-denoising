import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pull_common as common
import pull_locations as locations

NATIVE_10M_BANDS = ("B02", "B03", "B04", "B08")


def downloadObservation(item, bounds, datesDir, row):
    stem = f"{item.datetime.strftime('%Y-%m-%d')}_{item.id}"
    nativePath = datesDir / f"{stem}.n10.npz"
    imagePath = datesDir / f"{stem}.npz"
    metadataPath = datesDir / f"{stem}.json"
    if nativePath.is_file() and imagePath.is_file() and metadataPath.is_file():
        return  #already done

    keys = []
    for band in NATIVE_10M_BANDS:
        keys.append(common.BANDS[band][0])
    wanted = {}  #asset url -> key
    for key in keys:
        wanted[item.assets[key].href] = key

    captured = {}
    originalReader = locations.readWindow

    def capture(href, window, *args, **kwargs):  #keeps the native 10 m arrays pullDate reads
        array = originalReader(href, window, *args, **kwargs)
        if href in wanted:
            captured[wanted[href]] = array
        return array

    locations.readWindow = capture
    try:
        locations.pullDate(item, bounds, datesDir, float(row["patch_clear"]))  #original 20 m processing
    finally:
        locations.readWindow = originalReader

    if imagePath.is_file() and metadataPath.is_file() and not captured:  #20 m saved by an earlier run
        for key in keys:
            captured[key] = originalReader(item.assets[key].href, bounds)
    for key in keys:
        if key not in captured:
            raise RuntimeError(f"Native 10 m bands not captured for {item.id}")

    arrays = []
    difference = 0  #native bands averaged to 20 m vs saved ones
    with np.load(imagePath, allow_pickle=False) as image:
        for key, band in zip(keys, NATIVE_10M_BANDS):
            array = captured[key]
            arrays.append(array)
            averaged = common.blockMeanDn(array).astype(np.int64)
            difference = max(difference, int(np.abs(averaged - image[band].astype(np.int64)).max()))
    if difference:
        raise ValueError(f"Native and averaged 10 m bands differ for {item.id}: {difference}")

    bandArrays = {}
    scales = []
    offsets = []
    for key, band, array in zip(keys, NATIVE_10M_BANDS, arrays):
        bandArrays[band] = array.astype(np.uint16)
        scale, offset = common.getScaleOffset(item, key, 1e-4)
        scales.append(scale)
        offsets.append(offset)
    np.savez_compressed(nativePath, **bandArrays, scale=np.array(scales, np.float32),
                        offset=np.array(offsets, np.float32), band_order=np.array(NATIVE_10M_BANDS),
                        max_dn_diff=np.array(difference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output window folder")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or manifest.get("catalogue") != common.STAC_URL:
        raise ValueError("Unsupported manifest version or catalogue")
    rows = manifest["observations"]
    ids = []
    for row in rows:
        ids.append(row["item_id"])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Manifest must contain unique scene IDs")

    savedManifest = args.out / "download_manifest.json"  #a rerun must ask for the same scenes
    if args.out.exists() and not savedManifest.is_file():
        raise FileExistsError(f"Existing output has no download manifest: {args.out}")
    if savedManifest.exists():
        previous = json.loads(savedManifest.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError(f"The existing window has different requested scenes: {args.out}")
    else:
        args.out.mkdir(parents=True)
        savedManifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    client = common.openClient()
    byId = {}
    for item in client.search(collections=[manifest["collection"]], ids=ids).items():
        byId[item.id] = item
    missing = []
    for itemId in ids:
        if itemId not in byId:
            missing.append(itemId)
    if missing:
        raise ValueError(f"Catalogue did not return these scenes: {missing}")

    datesDir = args.out / "dates"
    datesDir.mkdir(parents=True, exist_ok=True)
    left, bottom, right, top = manifest["site"]["bounds"]
    bounds = (float(left), float(bottom), float(right), float(top))
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {row['item_id']}", flush=True)
        downloadObservation(byId[row["item_id"]], bounds, datesDir, row)

    (args.out / "site.json").write_text(json.dumps(manifest["site"], indent=2) + "\n", encoding="utf-8")
    with (args.out / "timeseries.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "done.json").write_text(json.dumps({"n_dates": len(rows)}) + "\n", encoding="utf-8")
    print(f"Downloaded {len(rows)} observations to {args.out}")


if __name__ == "__main__":
    main()
