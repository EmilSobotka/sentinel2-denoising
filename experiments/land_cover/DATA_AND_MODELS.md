# Data and model credits

The test-patch list, labels and example inputs in this folder are derived from
[BigEarthNet v2 / reBEN](https://doi.org/10.5281/zenodo.10891137), created by
Kai Norman Clasen, Leonard Hackel, Tom Burgert, Gencer Sumbul, Begüm Demir and
Volker Markl. The dataset is available under the
[Community Data License Agreement – Permissive 1.0](https://cdla.dev/permissive-1-0/).
The included data have been **changed**: they are a selection of the test set;
the example images have been resampled and normalised, and include denoised
variants and model predictions. The root MIT licence applies to this
repository's code and does not replace the source dataset licence.

The frozen classifier is
[BIFOLD-BigEarthNetv2-0/resnet50-s2-v0.2.0](https://huggingface.co/BIFOLD-BigEarthNetv2-0/resnet50-s2-v0.2.0),
published under the MIT licence. The SHA-256 of the included
`model.safetensors` is `f55f8a5416d326c7e3139a97c6866e606dfc2e5cde30d52e2ccc47ce5f8b9be5`.
The separate ResNet-18 weights are the five-seed classifiers trained for
this experiment.

Temporal observations are Sentinel-2 data downloaded via
[Earth Search](https://registry.opendata.aws/sentinel-2-l2a-cogs/). The
[BM3D package](https://pypi.org/project/bm3d/4.0.3/) is a separately
installed dependency available for non-commercial use under its own licence;
its software is not included in this repository.
