import math
from dataclasses import dataclass, fields
from pathlib import Path
import numpy as np
import pandas as pd
from common import ocmFile

N_META = 18


@dataclass
class SampleConfig:
    """Settings for picking target and context dates"""

    window: float = 45.0  #+-days around the target
    min_ctx: int = 2  #min context dates
    max_ctx: int = 6 #max context
    target_clear: float = 0.7  #minimum clear frac 
    min_valid: float = 0.3  #min valid pixels frac
    dilate_px: int = 6  #pixels arround cloud also masked
    input_policy: str = "legacy"

    @classmethod
    def fromDict(cls, d):
        known = set()
        for f in fields(cls):
            known.add(f.name)

        kwargs = {}
        for key, value in (d or {}).items():
            if key in known:
                kwargs[key] = value
        return cls(**kwargs)


class Location:
    def __init__(self, folder, meta):
        self.dir = Path(folder)
        self.locId = self.dir.name
        self.meta = meta

        #all sorted by time, day 
        ts = pd.read_csv(self.dir / "timeseries.csv").sort_values("datetime").reset_index(drop=True)
        ts["day"] = (pd.to_datetime(ts["datetime"]) - pd.Timestamp("2000-01-01")).dt.total_seconds() / 86400.0

        npzPaths = []
        for row in ts.itertuples():
            npzPaths.append(str(self.dir / "dates" / f"{row.datetime[:10]}_{row.item_id}.npz"))
        ts["npz"] = npzPaths
        self.ts = ts

        #item ids that should be corrected
        targetsFile = self.dir / "targets.txt"
        self.targets = targetsFile.read_text().split() if targetsFile.exists() else []

        #per date valid and snow fractions
        flagsFile = self.dir / "cache" / "flags.csv"
        if flagsFile.exists():
            flags = pd.read_csv(flagsFile)[["item_id", "valid_frac", "snow_frac"]]
            self.ts = self.ts.merge(flags, on="item_id", how="left")

        #per date OmniCloudMask fractions
        ocmPath = ocmFile(self.dir / "dates" / "x.npz")
        self.hasOcm = ocmPath.exists()
        if self.hasOcm:
            self.addOcmFractions(ocmPath)

    def addOcmFractions(self, ocmPath):
        with np.load(ocmPath) as z:
            stems = z["stems"].astype(str)
            columns = {}
            for name in ("ref_frac", "clear_frac", "shadow_frac"):
                columns[name] = pd.Series(z[name], index=stems)

        for name, values in columns.items():
            column = []
            for npz in self.ts["npz"]:
                column.append(float(values.get(Path(npz).stem, np.nan)))
            self.ts[f"ocm_{name}"] = column

    def targetRows(self):
        rows = []
        for i, itemId in enumerate(self.ts["item_id"]):
            if itemId in self.targets:
                rows.append(i)
        return rows


def loadLocations(data, selectedCsv, ids=None, splits=None, requireOcm=False):
    selected = pd.read_csv(selectedCsv)
    if splits:
        selected = selected[selected["split"].isin(splits)]
    if ids is not None:
        selected = selected[selected["loc_id"].isin(list(ids))]

    locations = []
    for meta in selected.to_dict("records"):
        folder = Path(data) / meta["loc_id"]
        if (folder / "timeseries.csv").exists() and (folder / "done.json").exists():
            locations.append(Location(folder, meta))

    if not requireOcm:
        return locations

    #drop locations without OCM cache
    withOcm = []
    missing = []
    for loc in locations:
        if loc.hasOcm:
            withOcm.append(loc)
        else:
            missing.append(loc.locId)
    if missing:
        print(f"[data] {len(missing)} of {len(locations)} locations have no cache/ocm.npz "
              f"(run prepare_ocm.py) and are left out: {missing[:5]}", flush=True)
    return withOcm


def dateMetadata(row, tTarget, sameOrbit, aotMedian, feats):
    sunZenith = math.radians(90.0 - float(row["sun_elevation"]))
    sunAzimuth = math.radians(float(row["sun_azimuth"]))

    #viewing angles can be missing, use 0 and set a flag
    viewZenith = row.get("view_zenith", np.nan)
    viewAzimuth = row.get("view_azimuth", np.nan)
    viewMissing = not (np.isfinite(viewZenith) and np.isfinite(viewAzimuth))
    if viewMissing:
        viewZenith = 0.0
        viewAzimuth = 0.0
    else:
        viewZenith = math.radians(viewZenith)
        viewAzimuth = math.radians(viewAzimuth)

    #Sentinel-2a, 2b or 2c
    platform = str(row["platform"])[-1].lower()

    aot = float(row["AOT_mean"]) if np.isfinite(row["AOT_mean"]) else 0.0
    waterVapour = float(row["WVP_mean"]) if np.isfinite(row["WVP_mean"]) else 0.0

    return np.array([
        (row["day"] - tTarget) / 30.0,  #time to the target in months
        math.cos(sunZenith),
        math.sin(sunAzimuth),
        math.cos(sunAzimuth),
        math.cos(viewZenith),
        math.sin(viewAzimuth),
        math.cos(viewAzimuth),
        float(viewMissing),
        float(platform == "a"),
        float(platform == "b"),
        float(platform == "c"),
        float(sameOrbit),
        aot / 0.2,
        waterVapour / 2.0,
        (aot - aotMedian) / 0.1,
        *feats,
    ], np.float32)
