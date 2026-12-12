import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from experiment_utils import ARMS, digest

HERE = Path(__file__).resolve().parent


def run(script, *arguments):
    command = [sys.executable, str(HERE / script), *map(str, arguments)]
    print("\n>>> " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def prepareExamples(out):
    with np.load(HERE / "example/inputs.npz", allow_pickle=False) as example:
        for i, patchId in enumerate(example["patch_ids"].astype(str)):
            with np.load(HERE / "data/precomputed_corrnet" / f"{patchId}.npz", allow_pickle=False) as correction:
                enabled = bool(correction["applied"])
            values = {arm: example[arm][i] for arm in ARMS}
            path = out / f"{patchId}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if bool(saved["correction_enabled"]) != enabled or any(not np.array_equal(saved[arm], values[arm]) for arm in ARMS):
                        raise ValueError(f"Existing example input differs: {path}")
            else:
                np.savez_compressed(path, **values, correction_enabled=enabled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--batch", type=Path, help="Downloaded patch folder")
    select.add_argument("--example", action="store_true", help="Use ten prepared example inputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corrections", type=Path, default=HERE / "data/precomputed_corrnet")
    context = parser.add_mutually_exclusive_group()
    context.add_argument("--context-manifest", type=Path, help="Download the recorded context observations first")
    context.add_argument("--context-dir", type=Path, help="Use previously downloaded context blocks")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=0)
    args = parser.parse_args()
    if args.example and (args.context_manifest or args.context_dir):
        parser.error("Context options require --batch")
    if args.context_manifest and not args.context_manifest.is_file():
        raise FileNotFoundError(f"Recorded context manifest not found: {args.context_manifest}")
    selection = None
    if not args.example:
        selection = args.batch / "test_patches.csv"
        with selection.open(newline="", encoding="utf-8") as file:
            expected = {row["patch_id"] for row in csv.DictReader(file)}
        available = {path.stem for path in (args.batch / "patches").glob("*.npz")}
        if not expected or available != expected:
            raise ValueError(f"Downloaded patches do not match selection: {len(available)}/{len(expected)}")
    settings = {"example": args.example, "batch": str(args.batch.resolve()) if args.batch else None,
                "selection_sha256": digest(selection) if selection else None,
                "context_manifest_sha256": digest(args.context_manifest) if args.context_manifest else None,
                "context_dir": str(args.context_dir.resolve()) if args.context_dir else None,
                "corrections": str(args.corrections.resolve()), "device": args.device,
                "threads": args.threads, "bootstrap": args.bootstrap}
    settingsPath = args.out / "run_settings.json"
    if settingsPath.exists():
        if json.loads(settingsPath.read_text(encoding="utf-8")) != settings:
            raise ValueError("Existing run uses different inputs or settings; choose another output folder")
    else:
        if args.out.exists() and any(args.out.iterdir()):
            raise ValueError("Output folder is not empty and has no matching run settings")
        args.out.mkdir(parents=True, exist_ok=True)
        settingsPath.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    inputs = args.out / "inputs"
    if args.example:
        inputs.mkdir(parents=True, exist_ok=True)
        prepareExamples(inputs)
    else:
        contextDir = args.context_dir
        if args.context_manifest:
            contextDir = args.out / "context"
            run("download_context.py", "--selection", selection, "--manifest", args.context_manifest,
                "--out", contextDir)
        corrections = args.corrections
        if contextDir:
            corrections = args.out / "corrnet_inputs"
            run("make_corrnet_inputs.py", "--batch", args.batch, "--context", contextDir,
                "--out", corrections, "--device", args.device, "--threads", args.threads)
        run("denoise_patches.py", "--batch", args.batch, "--out", inputs,
            "--corrections", corrections, "--device", args.device, "--threads", args.threads)
    run("evaluate_patches.py", "--inputs", inputs, "--out", args.out / "predictions",
        "--device", args.device, "--threads", args.threads)
    scores = args.out / "scores"
    completed = scores / "workflow_complete.json"
    if completed.exists():
        if json.loads(completed.read_text(encoding="utf-8")) != {"bootstrap": args.bootstrap}:
            raise ValueError("Existing scores use different settings")
        if not all((scores / name).is_file() for name in ("scores.csv", "paired_differences.csv", "scores_by_seed.csv")):
            raise ValueError("Score completion marker exists but files are missing")
        print(f"Reusing completed scores in {scores}")
    else:
        run("score_land_cover.py", "--predictions", args.out / "predictions", "--out", scores,
            "--bootstrap", args.bootstrap)
        completed.write_text(json.dumps({"bootstrap": args.bootstrap}) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
