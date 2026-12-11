"""Run SL2P on the raw Sentinel-2 observation for GROUNDED ESU 894."""

from pathlib import Path

import numpy as np
import pandas as pd

import grounded_io as gio
import grounded_reduce as reduce
from retrieval import SL2P

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "experiments/plant_parameter/example"
SL2P_PATH = ROOT / "external/SL2P-PYTHON"

#the field measurement and the image it was matched to
ESU_ID = "894"
ITEM_ID = "S2A_10TER_20180627_0_L2A"
TRAITS = ("lai", "fapar", "fcover")


def main():
    #read the observation and its acquisition metadata
    window = gio.Window(EXAMPLE / "ABBY_w1")
    image = gio.readDate(window, ITEM_ID)

    #find the field measurement matched to this observation
    matchups = pd.read_csv(EXAMPLE / "grounded_scan_matchups.csv", dtype={"esu_id": str})
    matches = matchups.loc[matchups["esu_id"] == ESU_ID]
    if len(matches) != 1:
        raise ValueError(f"Expected one matchup for ESU {ESU_ID}, found {len(matches)}")
    field = matches.iloc[0]
    if field["item_id"] != ITEM_ID or field["window_id"] != window.windowId:
        raise ValueError("The field measurement does not match the selected image")

    #select the pixels whose centres fall within the field footprint
    x, y = reduce.plotXy(field["lon"], field["lat"], window.crs)
    footprint = reduce.footprintWeights(x, y, field["footprint_m"], window.left, window.top, image.scl.shape)
    if footprint is None:
        raise ValueError("The field footprint is outside the image")
    rows, cols, weights = footprint
    if not reduce.footprintOk(image.scl, rows, cols):
        raise ValueError("The field footprint does not meet the SCL criteria")

    #average the selected pixels into one spectrum (SL2P wants one row per sample)
    bands20 = gio.sl2pStack20(image.r10, image.r20)
    spectrum = reduce.reduceStack(bands20, rows, cols, weights)[None, :]
    if not np.isfinite(spectrum).all():
        raise ValueError("The field spectrum contains missing values")

    #run SL2P with the angles of this observation
    geometry = np.asarray([window.geometry(ITEM_ID)], dtype=float)
    model = SL2P(SL2P_PATH, variables=TRAITS)
    predictions, _ = model.predict(spectrum, geometry)

    print(f"ESU: {ESU_ID}")
    print(f"Observation: {ITEM_ID}")
    print(f"Footprint pixels: {len(rows)}")
    for trait in TRAITS:
        print(f"{trait.upper()}: {predictions[trait][0]:.6f}")


if __name__ == "__main__":
    main()