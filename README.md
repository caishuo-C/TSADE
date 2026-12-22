# TSADE

Research code for **“Divide-and-Conquer: Tree-structured Strategy with Answer
Distribution Estimator for Goal-Oriented Visual Dialogue”** (AAAI 2025).
[Paper](https://doi.org/10.1609/aaai.v39i2.32187) ·
[Citation metadata](CITATION.cff)

TSADE encourages a questioner to divide its current set of candidate objects
approximately in half while retaining task-success feedback. The paper studies
this training-time strategy on GuessWhat?! and VisDial; it adds no model
parameters or inference-time reward computation.

## What's in this release

- [`guesswhat/baseline_TSADE/`](guesswhat/baseline_TSADE/src) and
  [`guesswhat/ADVSE_TSADE/`](guesswhat/ADVSE_TSADE/src) contain the two local
  GuessWhat?! research-code snapshots, based on the GuessWhat?! and ADVSE
  projects respectively. See the [GuessWhat?! guide](guesswhat/README.md) for
  the implemented reward variants and entry points.
- [`visdial/patches/`](visdial/patches) contains **two alternative, small
  patches** against ReeQ / Entity_Questioner at commit
  `90854efc45ad0649771bb5fe75603b53ff1e61aa`: TSADE *with* and *without*
  the original task reward `r_o`. See the [VisDial guide](visdial/README.md).
  The upstream ReeQ tree is not copied here.

> [!IMPORTANT]
> This is a release of research artifacts, **not** a turnkey reproduction of
> every paper result. GuessWhat?! configuration JSONs, datasets, image
> features, pretrained checkpoints and experiment identifiers are absent.
> VisDial needs upstream code, its data/features, and pretrained models.
> No GPU training or end-to-end metric reproduction was verified for this
> release. Do not interpret the commands below as evidence that the published
> numbers were reproduced from a fresh clone.

## Getting started

Clone the code, then follow the guide for the benchmark you want to use:

```sh
git clone https://github.com/caishuo-C/TSADE.git
cd TSADE
```

**GuessWhat?!** The baseline snapshot does not contain a complete pinned
environment. The ADVSE snapshot includes a legacy Linux Conda export
(`guesswhat/ADVSE_TSADE/environment.yml`, Python 3.6.13 and TensorFlow 1.14).
Supply the external GuessWhat?!/COCO data, precomputed image features,
configuration files and the model checkpoints required by the chosen script.
The [GuessWhat?! guide](guesswhat/README.md) shows example invocation and
explains which reward formulas are present in these snapshots.

**VisDial** Clone the [upstream ReeQ repository](https://github.com/zd11024/Entity_Questioner),
check out the exact base commit, and apply **one** patch:

```sh
cd ..
git clone https://github.com/zd11024/Entity_Questioner.git reeq-tsade
cd reeq-tsade
git checkout 90854efc45ad0649771bb5fe75603b53ff1e61aa
git apply --check ../TSADE/visdial/patches/tsade-with-ro.patch
git apply ../TSADE/visdial/patches/tsade-with-ro.patch
```

Choose `tsade-without-ro.patch` instead for the rank-shaped alternative;
never stack the two patches. The [VisDial guide](visdial/README.md) covers
dependencies, upstream training scripts, and the missing data/weights.

## Reproducibility and availability

- **Code:** these two GuessWhat?! snapshots and the two ReeQ-based VisDial
  patch variants are available here. The VisDial base is pinned to the full
  upstream commit above; the GuessWhat?! snapshots are not a clean upstream
  checkout with a documented commit-level diff.
- **Data and weights:** no COCO/GuessWhat?! or VisDial datasets, extracted
  features, vocabulary files, model checkpoints, or experiment logs are
  distributed. Obtain them under their own terms from the respective upstream
  projects. The existing scripts may require additional preparation.
- **Environment:** the ADVSE Conda export is a historical Linux environment,
  not a tested cross-platform lockfile. Upstream ReeQ's README says PyTorch
  1.4.0, while its `requirements.txt` pins 1.6.0; use a compatible environment
  and treat this mismatch as unresolved, not as a tested installation recipe.
- **Verification:** source syntax, release contents, and both patch applications
  can be checked without data. Full training, evaluation, hardware/runtime
  requirements, seeds, and exact paper-table reproduction remain unverified.

## Attribution and license

Original TSADE contributions are released under [Apache-2.0](LICENSE).
Both GuessWhat?!-based projects contain third-party code; their attribution
and retained notices are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The VisDial patches do not grant any rights over the upstream ReeQ code or
externally obtained datasets and checkpoints.

## Citation

```bibtex
@article{cai2025divide,
  title   = {Divide-and-Conquer: Tree-structured Strategy with Answer Distribution Estimator for Goal-Oriented Visual Dialogue},
  author  = {Cai, Shuo and Han, Xinzhe and Wang, Shuhui},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume  = {39},
  number  = {2},
  pages   = {1917--1925},
  year    = {2025},
  doi     = {10.1609/aaai.v39i2.32187}
}
```
