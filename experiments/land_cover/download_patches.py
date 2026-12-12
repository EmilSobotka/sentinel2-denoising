import argparse
import json
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import zstandard
from rasterio.io import MemoryFile

from experiment_utils import BANDS, BANDS10

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/land_cover/data"
ARCHIVE = "https://zenodo.org/records/10891137/files/BigEarthNet-S2.tar.zst?download=1"
FILENAME = re.compile(r"(.+)_(B02|B03|B04|B05|B06|B07|B08|B8A|B11|B12)\.tiff?$", re.I)


def prepareInput(bands, statistics):
    #Match the original reBEN loader: nearest-neighbour to 120x120
    arrays = []
    for band in BANDS:
        value = torch.from_numpy(np.asarray(bands[band], dtype=np.float32))
        if value.shape != (120, 120):
            value = F.interpolate(value[None, None], size=(120, 120), mode="nearest")[0, 0]
        arrays.append(value.numpy())
    image = np.stack(arrays)
    mean = np.asarray(statistics["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(statistics["std"], dtype=np.float32)[:, None, None]
    return (image - mean) / std


def selectPatches(args):
    patches = pd.read_csv(DATA / "test_patches.csv", dtype={"patch_id": str})
    labels = pd.read_csv(DATA / "test_labels.csv", dtype={"patch_id": str})
    if len(patches) != 10000 or patches.patch_id.duplicated().any():
        raise ValueError("The paper test list must contain 10,000 unique patches")
    patches = patches.merge(labels, on="patch_id", how="left", validate="one_to_one")
    if patches.filter(like="class_").isna().any().any():
        raise ValueError("Some selected test patches have no saved labels")
    if args.patch:
        unknown = set(args.patch) - set(patches.patch_id)
        if unknown:
            raise ValueError(f"Patch IDs not in the test set: {sorted(unknown)}")
        patches = patches[patches.patch_id.isin(args.patch)]
    elif args.limit is not None:
        patches = patches.iloc[args.offset:args.offset + args.limit]
    if patches.empty:
        raise ValueError("The selection contains no patches")
    return patches


def savePatch(patchId, partDir, output, statistics):
    arrays = {band: np.load(partDir / f"{band}.npy", allow_pickle=False) for band in BANDS}
    image = prepareInput(arrays, statistics)
    target = output / f"{patchId}.npz"
    temporary = output / f"{patchId}.tmp.npz"
    np.savez_compressed(temporary, **arrays, classifier_input=image)
    temporary.replace(target)  #a completed patch appears only after writing finishes
    for band in BANDS:
        (partDir / f"{band}.npy").unlink()
    partDir.rmdir()


def extractPatches(archive, patches, output, statistics):
    images = output / "patches"
    partial = output / "partial"
    images.mkdir(exist_ok=True)
    partial.mkdir(exist_ok=True)
    wanted = set(patches.patch_id)
    completed = {patch for patch in wanted if (images / f"{patch}.npz").is_file()}
    if completed == wanted:
        print("All selected patches are already available.")
        return

    if archive.startswith(("https://", "http://")):
        source = urllib.request.urlopen(archive, timeout=120)
    else:
        source = Path(archive).open("rb")
    print(f"Reading archive; {len(completed)}/{len(wanted)} patches already available", flush=True)
    with source, zstandard.ZstdDecompressor().stream_reader(source) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for number, member in enumerate(tar, 1):
                if number % 100000 == 0:
                    print(f"Scanned {number} archive entries; found {len(completed)}/{len(wanted)} patches", flush=True)
                if not member.isfile():
                    continue
                match = FILENAME.fullmatch(Path(member.name).name)
                if not match:
                    continue
                patchId, band = match.group(1), match.group(2).upper()
                if patchId not in wanted or patchId in completed:
                    continue
                with MemoryFile(tar.extractfile(member).read()) as memory:
                    with memory.open() as image:
                        bandData = image.read(1)
                expectedSize = (120, 120) if band in BANDS10 else (60, 60)
                if bandData.shape != expectedSize:
                    raise ValueError(f"Unexpected {band} shape for {patchId}: {bandData.shape}")
                partDir = partial / patchId
                partDir.mkdir(exist_ok=True)
                temporary = partDir / f"{band}.tmp.npy"
                np.save(temporary, bandData, allow_pickle=False)
                temporary.replace(partDir / f"{band}.npy")
                if all((partDir / f"{name}.npy").is_file() for name in BANDS):
                    savePatch(patchId, partDir, images, statistics)
                    completed.add(patchId)
                    print(f"Prepared {len(completed)}/{len(wanted)}: {patchId}", flush=True)
                    if completed == wanted:
                        break
    missing = wanted - completed
    if missing:
        raise ValueError(f"Archive ended before finding {len(missing)} selected patches: {sorted(missing)[:10]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="select all 10,000 test patches")
    selection.add_argument("--limit", type=int, help="select the first N patches")
    selection.add_argument("--patch", nargs="+", help="select particular test patch IDs")
    parser.add_argument("--offset", type=int, default=0, help="skip patches before --limit")
    parser.add_argument("--out", type=Path, default=ROOT / "data_downloads/land_cover")
    parser.add_argument("--archive", default=ARCHIVE, help="official tar.zst URL or local archive")
    parser.add_argument("--dry-run", action="store_true", help="show selection without writing or downloading")
    parser.add_argument("--list-only", action="store_true", help="save selection without downloading")
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--offset must be nonnegative and --limit must be positive")
    if args.offset and args.limit is None:
        parser.error("--offset requires --limit")

    patches = selectPatches(args)
    print(f"Selected {len(patches)} test patches", flush=True)
    for patchId in patches.patch_id.head(10):
        print(f"  {patchId}", flush=True)
    if args.dry_run:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    selectionPath = args.out / "test_patches.csv"
    if selectionPath.exists():
        previous = selectionPath.read_text(encoding="utf-8")
        if previous != patches.to_csv(index=False, lineterminator="\n"):
            raise ValueError("Output contains a different selection; choose another --out folder")
    else:
        selectionPath.write_text(patches.to_csv(index=False, lineterminator="\n"), encoding="utf-8")
    if args.list_only:
        return

    sourcePath = args.out / "archive_source.json"
    source = args.archive if args.archive.startswith(("https://", "http://")) else str(Path(args.archive).resolve())
    if sourcePath.exists():
        if json.loads(sourcePath.read_text(encoding="utf-8"))["archive"] != source:
            raise ValueError("Output was started with a different archive; choose another --out folder")
    else:
        sourcePath.write_text(json.dumps({"archive": source}, indent=2) + "\n", encoding="utf-8")
    statistics = json.loads((DATA / "normalisation.json").read_text(encoding="utf-8"))
    if statistics["bands"] != list(BANDS):
        raise ValueError("Unexpected band order in normalisation constants")
    extractPatches(args.archive, patches, args.out, statistics)
    print(f"Prepared patches saved in {args.out / 'patches'}")


if __name__ == "__main__":
    main()
