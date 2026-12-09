import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_comparison(raw, corrected, valid, rgb_bands, model_name, output, stretch_rgb=None):
    raw_rgb = raw[list(rgb_bands)].transpose(1, 2, 0)
    corrected_rgb = corrected[list(rgb_bands)].transpose(1, 2, 0)
    valid = np.asarray(valid, dtype=bool)
    valid &= np.isfinite(raw_rgb).all(axis=2) & np.isfinite(corrected_rgb).all(axis=2)
    if not valid.any():
        raise ValueError("No valid RGB pixels are available for the comparison.")
    stretch_source = raw_rgb if stretch_rgb is None else stretch_rgb
    finite = stretch_source[np.isfinite(stretch_source)]
    if not finite.size:
        raise ValueError("No finite RGB values are available for the display stretch.")
    low, high = np.percentile(finite, [2, 98])
    high = max(high, low + 0.001)
    raw_display = np.clip(np.nan_to_num((raw_rgb - low) / (high - low)), 0, 1) ** (1 / 1.2)
    corrected_display = np.clip(np.nan_to_num((corrected_rgb - low) / (high - low)), 0, 1) ** (1 / 1.2)
    raw_display[~valid] = 0.8
    corrected_display[~valid] = 0.8

    difference = np.mean(np.abs(corrected_rgb - raw_rgb), axis=2)
    difference = np.ma.masked_where(~valid, difference)
    upper = max(float(np.percentile(difference.compressed(), 99)), 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    axes[0].imshow(raw_display)
    axes[1].imshow(corrected_display)
    changes = axes[2].imshow(difference, cmap="magma", vmin=0, vmax=upper)
    for ax, title in zip(axes, ("Raw", model_name, "Mean absolute RGB change")):
        ax.set_title(title)
        ax.axis("off")
    fig.colorbar(changes, ax=axes[2], shrink=0.8, label="Reflectance")
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


