import argparse
import sys
from pathlib import Path
import numpy as np

#make the DualRes-BSN code importable
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/models/dualres_bsn"))
from infer import DualResDenoiser, validity
from visualization import save_comparison


def main():
    parser = argparse.ArgumentParser(description="Denoise one date with DualRes-BSN.")
    parser.add_argument("--input", type=Path, default=ROOT / "examples/abby_2018_08_21/dualres_input.npz",
                        help="npz file with r10, r20 and scl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/dualres_bsn/dualres_c0_best.pt",
                        help="trained model")
    parser.add_argument("--date", type=int, help="date index for an input containing multiple dates")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/dualres.npz", help="where to save the result")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    #read one date, the validity mask (scl) is the same for all dates
    data = np.load(args.input, allow_pickle=False)
    r10 = data["r10"]
    r20 = data["r20"]
    if r10.ndim == 4 and r20.ndim == 4:
        date = 1 if args.date is None else args.date
        if date < 0 or date >= len(r10) or date >= len(r20):
            parser.error("date index is outside the available observations")
        r10, r20 = r10[date], r20[date]
        label = f"date {date}"
    elif r10.ndim == 3 and r20.ndim == 3:
        if args.date not in (None, 0):
            parser.error("this input contains one date; omit --date or use --date 0")
        label = "single date"
    else:
        parser.error("r10 and r20 must both contain one date or both contain multiple dates")
    r10, r20 = r10.astype(np.float32), r20.astype(np.float32)
    scl = data["scl"]
    data.close()
    print(f"Loaded {label}: 10 m bands {r10.shape}, 20 m bands {r20.shape}")

    #load the model, the noise level is estimated from the image itself
    denoiser = DualResDenoiser.fromCkpt(args.checkpoint, device=args.device, mode="posterior", sigmaMode="estimate",
                                        grid=8)

    #denoise both grids at once
    corrected10, corrected20 = denoiser.denoise(r10, r20, scl=scl)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, corrected10=corrected10, corrected20=corrected20)
    print(f"Saved the denoised date to {args.out}")

    #use the same validity rules as the denoiser
    valid10, _ = validity(r10, r20, scl, denoiser.dilatePx)
    figure = args.out.with_suffix(".png")
    save_comparison(r10, corrected10, valid10, (2, 1, 0), "DualRes-BSN", figure)
    print(f"Saved the visual comparison to {figure}")


if __name__ == "__main__":
    main()
