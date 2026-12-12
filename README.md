# Self-supervised Sentinel-2 denoising

This repository will contain all code required to recreate the experiments and results listed in the paper.
It currently includes the code and model weights to run CorrNet and DualRes-BSN,
and the plant-parameter retrieval and land-cover classification experiments.
See the [plant-parameter README](experiments/plant_parameter/README.md) and
[land-cover README](experiments/land_cover/README.md) for their setup and commands.
The remaining experiments will be added later.

## Setup

Use Python 3.11 and a virtual environment:

```bash
python -m venv .venv
```

Activate it (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate`
on Linux/macOS), then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The examples default to CPU. `--device cuda` can be used with a working CUDA
PyTorch installation. Model files must be trusted: the inference loaders use
PyTorch checkpoint deserialization.

## Run the examples

```bash
python run_corrnet.py
python run_dualres.py
```

Outputs are written to `outputs/corrnet.npz` and `outputs/dualres.npz`.
Each script also saves a PNG next to its output, showing the raw and denoised
true-colour image and the mean absolute change across the RGB bands. 

## Example data and input formats

### CorrNet

The default example is the Abby Road, Washington observation from 21 August
2018 shown in Figure 3 of the paper. Its Sentinel-2 item is
`S2B_10TER_20180821_1_L2A`. `examples/abby_2018_08_21/corrnet_input.npz`
contains the target and the six context observations used for the paper's
correction; their IDs are listed in `example.json`. The input `.npz` has:

- `x`: `(dates, 12, height, width)` surface reflectance at 20 m. The target is
  first, followed by context observations. Band order is B01, B02, B03, B04,
  B05, B06, B07, B08, B8A, B09, B11, B12.
- `validity`: `(dates, height, width)` valid-pixel masks.
- `metadata`: `(dates, 18)` encoded acquisition and image features. See
  `dateMetadata` in `src/models/corrnet/data.py` for the precise ordering and
  scaling; the bundled example provides correctly constructed values.

The output contains the corrected target, the correction subtracted from the
target, and the coarse correction coefficients. Passing `--input` to
`run_corrnet.py` allows use of another NPZ with these fields and conventions.

### DualRes-BSN

The default input, `examples/abby_2018_08_21/dualres_input.npz`, contains the
same target observation as the CorrNet example. Its fields are:

- `r10`: `(4, 312, 312)`, bands B02, B03, B04 and B08.
- `r20`: `(6, 156, 156)`, bands B05, B06, B07, B8A, B11 and B12.
- `scl`: `(156, 156)`, the Sentinel-2 scene-classification layer.

The output contains `corrected10` and `corrected20`. Inputs containing several
dates are also supported: `--date` selects a zero-based index. For example,
`examples/sentinel2_three_dates.npz` contains three dates from crop patch 10003.
Its 20 m bands were derived from the stored 10 m crop inputs and its shared mask
is not the original scene-classification layer.

## Example data attribution

The examples contain modified Copernicus Sentinel data (2018, 2019 and 2023).
The DualRes-BSN example includes a validity mask derived in part from the
PASTIS dataset by Vivien Sainte Fare Garnot and Loic Landrieu,
[DOI: 10.5281/zenodo.5012942](https://doi.org/10.5281/zenodo.5012942),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The PASTIS-derived mask was combined with image-validity and cloud masks and
aggregated to the example grid.

Sentinel-2 imagery was accessed through the
[Earth Search Sentinel-2 collection](https://registry.opendata.aws/sentinel-2-l2a-cogs/).
The [Copernicus Sentinel data legal notice](https://cds.climate.copernicus.eu/licences/ec-sentinel)
describes the terms for using and distributing Sentinel data. These data
terms do not determine the licence for this repository's code or models.

## Licence

The code and model weights are released under the [MIT licence](LICENSE).
The example data remain subject to the attribution and terms described above.
