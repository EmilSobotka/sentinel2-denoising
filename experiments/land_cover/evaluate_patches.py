import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import classifiers
from experiment_utils import digest

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    paths = sorted(args.inputs.glob("*.npz"))
    if not paths:
        raise ValueError(f"No prepared inputs in {args.inputs}")
    ids = [path.stem for path in paths]
    labels = pd.read_csv(HERE / "data/test_labels.csv", dtype={"patch_id": str}).set_index("patch_id")
    if not set(ids).issubset(set(labels.index)):
        raise ValueError("Some inputs are not in the paper test set")
    labels = labels.loc[ids].to_numpy(dtype=np.int8)
    enabled = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if not set(classifiers.ARMS).issubset(data.files):
                raise ValueError(f"Missing denoising inputs in {path}")
            enabled.append(bool(data["correction_enabled"]))
    models = [HERE / "models/frozen_resnet50/model.safetensors"]
    models.extend(HERE / f"models/seed_{seed}/{arm}.pt" for seed in range(42, 47) for arm in classifiers.ARMS)
    plan = {"patch_ids": ids, "input_sha256": [digest(path) for path in paths],
            "labels_sha256": digest(HERE / "data/test_labels.csv"),
            "weights_sha256": [digest(path) for path in models],
            "code_sha256": [digest(HERE / name) for name in ("classifiers.py", "evaluate_patches.py", "experiment_utils.py")],
            "device": args.device, "batch_size": args.batch_size, "torch_version": torch.__version__}
    planPath = args.out / "plan.json"
    if planPath.exists():
        if json.loads(planPath.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing classifier run uses different inputs, weights or settings")
    else:
        if args.out.exists() and any(args.out.iterdir()):
            raise FileExistsError(f"Output folder has no matching plan: {args.out}")
        args.out.mkdir(parents=True, exist_ok=True)
        planPath.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    partial = args.out / "partial"
    partial.mkdir(exist_ok=True)

    #Load one classifier at a time, keeping only its predictions in memory.
    outputs = {"frozen": {}, **{f"seed_{seed}": {} for seed in range(42, 47)}}
    for arm in classifiers.ARMS:
        for name in outputs:
            key = arm if name == "frozen" else f"{arm}_{arm}"
            saved = partial / f"{name}_{arm}.npy"
            if saved.exists():
                result = np.load(saved, allow_pickle=False)
                if result.shape != (len(paths), 19) or not np.isfinite(result).all():
                    raise ValueError(f"Invalid saved predictions: {saved}")
                outputs[name][key] = result
                print(f"Reusing {name}, {arm}: {len(paths)} patches", flush=True)
                continue
            model = (classifiers.loadFrozen(args.device) if name == "frozen" else
                     classifiers.loadRetrained(arm, int(name.split("_")[1]), args.device))
            probabilities = []
            for start in range(0, len(paths), args.batch_size):
                images = []
                for path in paths[start:start + args.batch_size]:
                    with np.load(path, allow_pickle=False) as data:
                        images.append(data[arm])
                probabilities.append(classifiers.predict(model, np.stack(images), args.device))
            outputs[name][key] = np.concatenate(probabilities)
            temporary = saved.with_name(saved.stem + ".tmp.npy")
            np.save(temporary, outputs[name][key], allow_pickle=False)
            temporary.replace(saved)
            print(f"{name}, {arm}: {len(paths)} patches", flush=True)
    for name, predictions in outputs.items():
        temporary = args.out / f"{name}.tmp.npz"
        np.savez_compressed(temporary, patch_ids=np.asarray(ids), labels=labels,
                            correction_enabled=np.asarray(enabled), **predictions)
        temporary.replace(args.out / f"{name}.npz")
    print(f"Saved predictions in {args.out}")


if __name__ == "__main__":
    main()
