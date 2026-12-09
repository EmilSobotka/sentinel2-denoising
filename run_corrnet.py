import argparse
import sys
from pathlib import Path
import numpy as np

#make the CorrNet code importable
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/models/corrnet"))
from infer import correct, loadModel
from visualization import save_comparison


def main():
    parser = argparse.ArgumentParser(description="Run CorrNet on one target image and its context dates.")
    parser.add_argument("--input", type=Path,
                        default=ROOT / "examples/abby_2018_08_21/corrnet_input.npz",
                        help="npz file with x, validity and metadata (target first)")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/corrnet/corrnet_fine80_best.pt",
                        help="trained model")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/corrnet.npz", help="where to save the result")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    #read the input, the first date is the target, the others are the context dates
    data = np.load(args.input, allow_pickle=False)
    reflectance = data["x"].astype(np.float32)
    validity = data["validity"].astype(np.float32)
    metadata = data["metadata"].astype(np.float32)
    data.close()
    print(f"Loaded target and {len(reflectance) - 1} context dates from {args.input.name}")

    #load the model and correct the target
    model, _ = loadModel(args.checkpoint, device=args.device)
    result = correct(model, reflectance, validity, metadata, device=args.device)

    #save the corrected target, the correction that was subtracted and the 240 m coefficients
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, corrected=result["x_hat"], correction=result["delta"], coefficients=result["c"])
    print(f"Saved the corrected target to {args.out}")

    #show the target and its correction with the same true-colour brightness
    figure = args.out.with_suffix(".png")
    stretch_rgb = None
    example_input = ROOT / "examples/abby_2018_08_21/corrnet_input.npz"
    if args.input.resolve() == example_input.resolve():
        with np.load(ROOT / "examples/abby_2018_08_21/dualres_input.npz") as reference:
            stretch_rgb = reference["r10"][[2, 1, 0]].transpose(1, 2, 0)
    save_comparison(reflectance[0], result["x_hat"], validity[0] > 0,
                    (3, 2, 1), "CorrNet", figure, stretch_rgb)
    print(f"Saved the visual comparison to {figure}")

if __name__ == "__main__":
    main()
