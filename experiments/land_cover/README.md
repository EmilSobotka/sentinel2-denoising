# Land-cover classification

This experiment compares raw, CorrNet, DualRes-BSN, BM3D and CorrNet followed
by DualRes-BSN on 10,000 reBEN test patches. It uses a
[frozen ResNet-50](https://huggingface.co/BIFOLD-BigEarthNetv2-0/resnet50-s2-v0.2.0)
and five separately trained ResNet-18 models per input method. Both predict
probabilities for 19 land-cover classes from ten Sentinel-2 bands.

Run the commands below from the repository root:

```bash
pip install -r requirements.txt
pip install -r experiments/land_cover/requirements.txt
```

The classifier weights use Git LFS and total approximately 1.2 GB. Install
Git LFS before cloning, or run `git lfs install` and `git lfs pull` in an
existing clone. See [data and model credits](DATA_AND_MODELS.md) for source and
licence information; the BM3D dependency is for non-commercial use.

## Try the examples

Classify one of the ten prepared patches:

```bash
python experiments/land_cover/run_classifier.py
python experiments/land_cover/run_classifier.py --model frozen --arm corrected
```

Use `--patch 0` through `--patch 9`, `--seed 42` through `--seed 46`, and
`--arm raw|corrected|dualres|bm3d|combined`. `corrected` means CorrNet;
`combined` means CorrNet followed by DualRes-BSN. Add `--device cuda` for a
compatible GPU. The examples are already normalised classifier inputs.

To run all classifiers and calculate scores on the ten prepared examples:

```bash
python experiments/land_cover/run_experiment.py --example --out outputs/land_cover_example
```

This uses saved inputs and weights; it does not rerun denoising or training.

## Download and evaluate patches

Download ten patches from the [BigEarthNet v2 archive](https://zenodo.org/records/10891137):

```bash
python experiments/land_cover/download_patches.py --limit 10 --out data_downloads/land_cover_10
```

Use `--all` for the full test set, `--offset 10 --limit 10` for the next
batch, or `--patch <patch_id>` for particular patches. `--dry-run` previews
the selection; `--list-only` saves it without downloading. A locally stored
archive can be supplied with `--archive <path>`.

The archive is approximately 63 GB and is streamed sequentially, so even a
small selection may require reading most of it. Only selected patches are saved.
Each contains the original bands and a normalised `classifier_input`.

Run the full comparison on a downloaded batch using the recorded context:

```bash
python experiments/land_cover/run_experiment.py --batch data_downloads/land_cover_10 --context-manifest experiments/land_cover/data/context_manifest.jsonl.gz --out outputs/land_cover_run
```

The included manifest contains the paper's candidate observation IDs, image
fingerprints, block geometry and recorded context-day offsets. The downloader
checks the images and CorrNet checks the recorded offsets and applicability.
The original records do not distinguish selected acquisitions with identical
rounded offsets. The complete image-to-results run has not yet been verified;
it is resource intensive and regenerated outputs can differ across hardware.
Repeat the same command to reuse completed work.

For the ten example patches, precomputed CorrNet inputs are also available in
`data/precomputed_corrnet/`. To use them instead of downloading context, omit
`--context-manifest`; select those patch IDs with `download_patches.py --patch`.
Other precomputed inputs can be supplied with `--corrections <folder>`. Each
`<patch_id>.npz` must contain the normalised `raw`, `corrected` and boolean
`applied` arrays.

## Recalculate the paper scores

The full test predictions are in `data/predictions/` and the paper tables in
`data/paper_results/`. Recalculate scores and paired differences without
rerunning the models:

```bash
python experiments/land_cover/score_land_cover.py --out outputs/land_cover_paper_scores
```

Add `--bootstrap 1000` for the paper's paired tile-date confidence intervals.
Point scores and paired differences have been checked against the saved tables.
