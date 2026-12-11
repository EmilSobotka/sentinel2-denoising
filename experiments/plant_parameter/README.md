# GROUNDED plant-parameter experiment

This folder contains the code for the plant-parameter experiment. It compares
raw Sentinel-2 observations with CorrNet, DualRes-BSN, CorrNet followed by
DualRes-BSN, and BM3D. For each method, the spectrum over a field footprint is
passed to SL2P to predict LAI, FAPAR and FCOVER. The predictions are compared
with the field measurements using RMSE.

The saved cohort contains 3,243 matchups. A **matchup** connects one field
measurement (an ESU) to a Sentinel-2 observation. The files in `data/` record
the frozen cohort, field locations, observation IDs, scene manifests and saved
paper predictions. The scripts use one combined cohort.
Precomputed CorrNet corrections for two example windows are included. The
complete set of corrections and field-level spectra is not yet included.

## Setup

Clone this repository to download the code and the two denoiser checkpoints:

```bash
git clone https://github.com/EmilSobotka/sentinel2-denoising.git
cd sentinel2-denoising
```

The checkpoints are included in `models/corrnet/` and `models/dualres_bsn/`;
they do not require a separate download. The SL2P code and coefficients for
the plant-parameter experiment are included in `external/SL2P-PYTHON/` along
with their original licence.

Run the remaining commands from the repository root with the virtual
environment activated:

```bash
pip install -r requirements.txt
```

The experiment uses BM3D 4.0.3. The separately installed
[BM3D package](https://pypi.org/project/bm3d/4.0.3/) is available for
non-commercial use under its own licence.

## 1. Run SL2P on one raw sample

The included example uses ESU 894 at Abby Road, matched to Sentinel-2 item
`S2A_10TER_20180627_0_L2A`:

```bash
python experiments/plant_parameter/run_raw_example.py
```

The expected output is approximately:

```text
LAI:    3.711404
FAPAR:  0.813234
FCOVER: 0.840138
```

## 2. Select matchups and download imagery

Preview a batch of ten matchups without writing files or downloading:

```bash
python experiments/plant_parameter/download_grounded.py --limit 10 --dry-run
```

Download the ten matchups:

```bash
python experiments/plant_parameter/download_grounded.py --limit 10 --out data_downloads/grounded_10
```

For other selections, use `--offset 10 --limit 10` for the next batch,
`--esu 894` for a specific ESU, or `--all` for the full cohort. Use a separate
`--out` folder for a different selection. Add `--list-only` to write the
selected `matchups.csv` and manifests without downloading imagery. For example:

```bash
python experiments/plant_parameter/download_grounded.py --all --list-only --out data_downloads/grounded_list
```

A download includes the selected target scenes and the saved candidate
observations within 45 days of each target, so that CorrNet can choose context.
It writes the selected `matchups.csv`, manifests and downloaded `windows/` into
the output folder. 

The full download requires substantial time, network traffic and disk space.
The manifests preserve the original scene IDs and metadata, but the remote
imagery may change; a later download is not guaranteed to be identical.

## 3. Run SL2P on a downloaded batch

After the download has finished, calculate predictions for the **raw** inputs:

```bash
python experiments/plant_parameter/run_sl2p_batch.py --batch data_downloads/grounded_10
```

This saves `data_downloads/grounded_10/sl2p_raw.csv`, with one row per ESU.
Use `--out <file>` to choose another output file. This command does not run
the denoisers or calculate the full experiment scores.

## 4. Run all five methods

To regenerate the corrections and run SL2P on the same batch:

```bash
python experiments/plant_parameter/run_grounded_experiment.py --batch data_downloads/grounded_10 --bm3d-workers 2 --torch-threads 4
```

This saves `predictions.csv` under
`data_downloads/grounded_10/plant_parameter_run/`. It processes each image
once for all matched fields and saves completed scene results so that the same
command can resume after interruption. To use a GPU for the neural networks,
add `--device cuda` in a working CUDA environment; BM3D still runs on CPU.
Use `--out <folder>` to choose a different run folder.

The saved paper applicability flags determine whether CorrNet was available
for each matchup. When it was unavailable, CorrNet uses raw data as fallback,
and the combined method applies DualRes-BSN to raw data. 

### Use precomputed CorrNet corrections

Precomputed CorrNet corrections for the first ten matchups are included. Use
them to skip CorrNet inference; the other methods are still computed:

```bash
python experiments/plant_parameter/run_grounded_experiment.py --batch data_downloads/grounded_10 --corrnet-corrections experiments/plant_parameter/data/precomputed_corrnet --out data_downloads/grounded_10/precomputed_corrnet_run --bm3d-workers 2 --torch-threads 4
```

## 5. Calculate scores

For regenerated or saved-CorrNet predictions:

```bash
python experiments/plant_parameter/grounded_scores.py data_downloads/grounded_10/plant_parameter_run/predictions.csv
```

For saved spectra, pass the CSV created by `run_saved_spectra.py` instead:

```bash
python experiments/plant_parameter/grounded_scores.py data_downloads/grounded_10/saved_spectra_predictions.csv
```

Both commands write `scores.csv` and `paired_differences.csv` next to the
prediction CSV. Differences are RMSE of the first arm minus RMSE of the second;
negative values favour the first arm. The default 95% paired interval resamples
sites 2,000 times with seed 42. Use `--bootstrap` and `--seed` to change those
settings. Intervals are not calculated when fewer than three sites are present.

## Recreate the full experiment

To regenerate the five methods from downloaded observations:

```bash
python experiments/plant_parameter/download_grounded.py --all --out data_downloads/grounded_all
python experiments/plant_parameter/run_grounded_experiment.py --batch data_downloads/grounded_all --bm3d-workers 2 --torch-threads 4
python experiments/plant_parameter/grounded_scores.py data_downloads/grounded_all/plant_parameter_run/predictions.csv
```

To recalculate the paper scores and paired intervals from the included
predictions, without rerunning the models:

```bash
python experiments/plant_parameter/grounded_scores.py experiments/plant_parameter/data/paper_predictions.csv
```

This writes the scores beside `paper_predictions.csv`. Precomputed field
spectra, if available for the full cohort, can also be used as described above.


## Data and third-party code

The source field measurements are from the [GROUNDED EO database](https://doi.org/10.5281/zenodo.14293472).
Sentinel-2 data are accessed through [Earth Search](https://registry.opendata.aws/sentinel-2-l2a-cogs/).
The SL2P implementation in `external/SL2P-PYTHON` retains its original licence
and attribution. Dataset terms are separate from this repository's code licence.
