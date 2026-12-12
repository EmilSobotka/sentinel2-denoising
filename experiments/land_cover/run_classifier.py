import argparse
import json
from pathlib import Path

import numpy as np

import classifiers

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("frozen", "retrained"), default="retrained")
    parser.add_argument("--arm", choices=classifiers.ARMS, default="raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patch", type=int, default=0, help="Example patch index, starting at zero")
    parser.add_argument("--input", type=Path, help="Prepared raw patch from download_patches.py")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    info = json.loads((HERE / "example/info.json").read_text(encoding="utf-8"))
    if args.input:
        if args.arm != "raw":
            parser.error("Downloaded patches contain raw inputs; use --arm raw")
        with np.load(args.input, allow_pickle=False) as data:
            image = data["classifier_input"][None, ...]
        patch_id = args.input.stem
    else:
        with np.load(HERE / "example/inputs.npz", allow_pickle=False) as data:
            images = data[args.arm]
            if not 0 <= args.patch < len(images):
                raise ValueError(f"Patch index must be between 0 and {len(images) - 1}")
            image = images[args.patch:args.patch + 1]
            patch_id = str(data["patch_ids"][args.patch])

    if args.model == "frozen":
        model = classifiers.loadFrozen(args.device)
    else:
        model = classifiers.loadRetrained(args.arm, args.seed, args.device)
    probabilities = classifiers.predict(model, image, args.device)[0]

    print(f"Patch: {patch_id}")
    print(f"Classifier: {args.model}; input: {args.arm}")
    if args.model == "retrained":
        print(f"Training seed: {args.seed}")
    print("\nClass probabilities:")
    for index in np.argsort(probabilities)[::-1]:
        print(f"{info['class_names'][index]}: {probabilities[index]:.4f}")


if __name__ == "__main__":
    main()
