"""Run SL2P on the raw observations in a downloaded GROUNDED batch."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import grounded_io as gio
import grounded_reduce as reduce
from retrieval import SL2P


ROOT = Path(__file__).resolve().parents[2]
TRAITS = ("lai", "fapar", "fcover")


def fieldSpectrum(field, window, image, bands20):
    #select the same field footprint used for the raw experiment
    x, y = reduce.plotXy(field["lon"], field["lat"], window.crs)
    footprint = reduce.footprintWeights(x, y, field["footprint_m"],
                                        window.left, window.top, image.scl.shape)
    if footprint is None:
        raise ValueError("The field footprint is outside the image")
    rows, cols, weights = footprint
    if not reduce.footprintOk(image.scl, rows, cols):
        raise ValueError("The field footprint does not meet the SCL criteria")
    spectrum = reduce.reduceStack(bands20, rows, cols, weights)
    if not np.isfinite(spectrum).all():
        raise ValueError("The field spectrum contains missing values")
    return spectrum, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=ROOT / "data_downloads/grounded_10",
                        help="download folder containing matchups.csv and windows")
    parser.add_argument("--out", type=Path, help="output CSV (default: sl2p_raw.csv in the batch folder)")
    args = parser.parse_args()
    output = args.out if args.out else args.batch / "sl2p_raw.csv"
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; choose another --out")

    matchups = pd.read_csv(args.batch / "matchups.csv", dtype={"esu_id": str})
    required = ("esu_id", "window_key", "window_id", "item_id", "lat", "lon", "footprint_m")
    for column in required:
        if column not in matchups or matchups[column].isna().any():
            raise ValueError(f"Missing values or column in matchup list: {column}")
    if matchups.empty or matchups["esu_id"].duplicated().any():
        raise ValueError("The matchup list must contain unique ESU IDs")

    #Check every window before starting so an unfinished download is reported early.
    for key in matchups["window_key"].unique():
        folder = args.batch / "windows" / str(key)
        if not (folder / "done.json").is_file():
            raise FileNotFoundError(f"Window download is incomplete: {folder}")

    model = SL2P(ROOT / "external/SL2P-PYTHON", variables=TRAITS)
    results = []
    total = len(matchups)
    for key, fields in matchups.groupby("window_key", sort=False):
        window = gio.Window(args.batch / "windows" / str(key))
        if set(fields["window_id"].astype(str)) != {str(window.site["window_id"])}:
            raise ValueError(f"Window metadata does not match the matchup list: {key}")

        #Several field measurements can use the same Sentinel-2 observation.
        for itemId, observations in fields.groupby("item_id", sort=False):
            image = gio.readDate(window, itemId)
            bands20 = gio.sl2pStack20(image.r10, image.r20)
            angles = np.asarray([window.geometry(itemId)], dtype=float)
            if not np.isfinite(angles).all():
                raise ValueError(f"Missing observation geometry for {itemId}")
            for _, field in observations.iterrows():
                esuId = field["esu_id"]
                try:
                    spectrum, nPixels = fieldSpectrum(field, window, image, bands20)
                except ValueError as error:
                    raise ValueError(f"ESU {esuId}, {itemId}: {error}") from error
                predictions, _ = model.predict(spectrum[None, :], angles)
                result = {"esu_id": esuId, "window_key": key, "window_id": field["window_id"],
                          "item_id": itemId, "footprint_pixels": nPixels}
                for trait in TRAITS:
                    value = float(predictions[trait][0])
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite {trait} prediction for ESU {esuId}")
                    result[f"raw__pred_{trait}"] = value
                results.append(result)
                print(f"[{len(results)}/{total}] ESU {esuId}: "
                      f"LAI {result['raw__pred_lai']:.4f}, "
                      f"FAPAR {result['raw__pred_fapar']:.4f}, "
                      f"FCOVER {result['raw__pred_fcover']:.4f}", flush=True)

    #Write only after every matchup has been processed successfully.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(results).to_csv(stream, index=False)
    print(f"Saved {len(results)} predictions to {output}")


if __name__ == "__main__":
    main()
