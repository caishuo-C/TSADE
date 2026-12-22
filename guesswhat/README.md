# GuessWhat?! implementations

This directory contains two local TSADE research-code snapshots rather than
installable packages or a complete reproduction bundle:

- [`baseline_TSADE/src/`](baseline_TSADE/src) extends the
  [GuessWhat?! baseline](https://github.com/GuessWhatGame/guesswhat). The
  checked-in reward in `src/guesswhat/models/looper/basic_looper.py` is the
  **FS with task-success reward + TSADE** configuration: success reward
  `5`, candidate-split reward `0.7`, and dialogue reward `0.8` in the final
  cumulative reward.
- [`ADVSE_TSADE/src/`](ADVSE_TSADE/src) extends
  [ADVSE-GuessWhat](https://github.com/zipengxuc/ADVSE-GuessWhat). The
  checked-in reward in `src/guesswhat/data_provider/qgen_hred_batchifier.py`
  is the **ADVSE with task-success reward + TSADE** configuration:
  `5 * success + 5 * dialogue + 0.7 * candidate`, with the candidate term
  gated on success.

The accompanying paper also reports ablations without the task-success
reward. These are **not** separate tested entry points in this release. The
original supplement described changing the baseline reward to
`dialogue + 0.7 * candidate` for DV without the task-success reward, and
changing the ADVSE reward to `dialogue + 0.7 * candidate` without gating the
candidate term for ADVSE without it. Do not mistake the checked-in files for
all of the paper's model/reward combinations.

## Before running

Obtain GuessWhat?!/COCO game data, image features, vocabularies, and any
required pretrained networks from the relevant upstream sources under their
own terms. Neither snapshot includes the experiment configuration JSONs,
pretrained checkpoints, dataset, image features, or the checkpoint identifiers
needed to reproduce the published results. The baseline snapshot also lacks
a pinned environment. ADVSE includes an **unverified historical Linux** Conda
export (`environment.yml`: Python 3.6.13, TensorFlow GPU 1.14.0); its build
pins and mirrored channels may not resolve on modern systems. Choose a
compatible GPU/CUDA environment instead of assuming a fresh Conda solve will
work. GPU selection is left to the caller (`CUDA_VISIBLE_DEVICES`) rather
than set inside the baseline scripts.

## Entry points

Run commands from the chosen snapshot's own directory after supplying the
missing files. The examples below illustrate *arguments*, not a validated
fresh-clone reproduction recipe.

```sh
cd guesswhat/baseline_TSADE
python src/guesswhat/train/train_qgen_reinforce.py \
  -data_dir /path/to/guesswhat-data -dict_file /path/to/dict.json \
  -img_dir /path/to/image-features -crop_dir /path/to/crop-features \
  -config /path/to/looper-config.json -exp_dir out/loop \
  -networks_dir /path/to/pretrained-networks \
  -oracle_identifier YOUR_ORACLE_ID -qgen_identifier YOUR_QGEN_ID \
  -guesser_identifier YOUR_GUESSER_ID
```

```sh
cd guesswhat/ADVSE_TSADE
python src/guesswhat/train/train_qgen_reinforce.py \
  -data_dir /path/to/guesswhat-data -dict_file /path/to/dict.json \
  -img_dir /path/to/rcnn-features.h5 \
  -config /path/to/advse-looper-config.json \
  -networks_dir /path/to/pretrained-networks -out_dir out/loop
```

The ADVSE RCNN builder expects an HDF5 file passed via `-img_dir` with
`img_features` and `names` datasets. For code paths using the alternative
`h5FeatureBuilder_rcnn`, supply an HDF5 file and a matching `.txt` filename
map. The guesser training entry point additionally expects a negative-sample
JSON (`-test_file`, defaulting to `<data_dir>/nag2.json`); it is not included.
Feature preparation and checkpoint compatibility have not been tested here.

Both source trees retain their upstream module structure and third-party
notices; see [attribution](../THIRD_PARTY_NOTICES.md). No training or
evaluation metric from the paper is claimed to have been rerun from this
release.
