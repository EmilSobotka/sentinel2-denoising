import argparse
import csv
import hashlib
import importlib.metadata
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from experiment_utils import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True, help="Downloaded reBEN patches")
    parser.add_argument("--context", type=Path, required=True, help="Output from download_context.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    with (args.context / "patches.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    paths = sorted((args.batch / "patches").glob("*.npz"))
    if not paths:
        raise ValueError("No downloaded patches in the batch")
    mapping = {row["patch_id"]: row for row in rows}
    if len(mapping) != len(rows) or not {path.stem for path in paths}.issubset(mapping):
        raise ValueError("Context mapping does not cover the downloaded patches")
    with np.load(HERE / "data/predictions/frozen.npz", allow_pickle=False) as paper:
        expected = dict(zip(paper["patch_ids"].astype(str), paper["correction_enabled"].astype(bool)))
    checkpointHash = digest(ROOT / "models/corrnet/corrnet_fine80_best.pt")
    code = [HERE / "corrnet_patch.py", HERE / "experiment_utils.py", *sorted((ROOT / "src/models/corrnet").glob("*.py"))]
    codeHash = hashlib.sha256("".join(digest(path) for path in code).encode()).hexdigest()
    blockHashes = {}
    for path in paths:
        row = mapping[path.stem]
        if not (args.context / "blocks" / row["block_key"] / "done.json").is_file():
            raise FileNotFoundError(f"Recorded context block is incomplete: {row['block_key']}")
        if row["block_key"] not in blockHashes:
            blockHashes[row["block_key"]] = digest(args.context / "blocks" / row["block_key"] / "download_manifest.json")
    args.out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(paths, 1):
        row = mapping[path.stem]
        print(f"[{i}/{len(paths)}] CorrNet: {path.stem}", flush=True)
        provenance = (digest(path), blockHashes[row["block_key"]], checkpointHash, codeHash,
                      args.device, str(args.threads), np.__version__, importlib.metadata.version("torch"))
        output = args.out / path.name
        if output.exists():
            with np.load(output, allow_pickle=False) as saved:
                if "provenance" not in saved or tuple(saved["provenance"].tolist()) != provenance or bool(saved["applied"]) != expected[path.stem]:
                    raise ValueError(f"Existing correction was produced with different inputs: {output}")
            print("  Reusing completed correction", flush=True)
            continue
        with tempfile.TemporaryDirectory(prefix="corrnet_", dir=args.out) as temp:
            subprocess.run([sys.executable, str(HERE / "corrnet_patch.py"), "--input", str(path),
                            "--window", str(args.context / "blocks" / row["block_key"]),
                            "--item", row["target_item"], "--out", temp,
                            "--device", args.device, "--threads", str(args.threads)], check=True)
            resultPath = Path(temp) / path.name
            with np.load(resultPath, allow_pickle=False) as result:
                applied = bool(result["applied"])
                values = {name: result[name] for name in result.files}
            if path.stem not in expected or applied != expected[path.stem]:
                raise ValueError(f"CorrNet applicability differs from the paper for {path.stem}; "
                                 "check the recorded imagery and alignment")
            np.savez_compressed(resultPath, **values, provenance=np.asarray(provenance))
            resultPath.replace(output)
    print(f"Saved CorrNet inputs in {args.out}", flush=True)


if __name__ == "__main__":
    main()
