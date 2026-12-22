# Third-party code and attribution

This release includes two research-code snapshots for GuessWhat?! and small
patches against ReeQ. Apache-2.0 in the repository root covers the original
TSADE contributions; it does not replace notices or separate license terms in
bundled third-party files. Dataset, feature, and model licenses must be checked
at their respective sources before downloading or redistributing them.

- `guesswhat/baseline_TSADE/src/`: derived from
  [GuessWhat?!](https://github.com/GuessWhatGame/guesswhat) (Apache-2.0), with
  local TSADE research changes. The included `generic/LICENSE` and
  `neural_toolbox/LICENSE` carry Apache-2.0 text.
- `guesswhat/ADVSE_TSADE/src/`: derived from
  [ADVSE-GuessWhat](https://github.com/zipengxuc/ADVSE-GuessWhat)
  (Apache-2.0), with local TSADE research changes. The included
  `generic/LICENSE` carries Apache-2.0 text.
- `guesswhat/baseline_TSADE/src/cocoapi/`: COCO API code; preserve its
  copyright and redistribution terms in `cocoapi/license.txt`.
- `visdial/patches/`: TSADE changes for
  [Entity_Questioner / ReeQ](https://github.com/zd11024/Entity_Questioner)
  at commit `90854efc45ad0649771bb5fe75603b53ff1e61aa`. No complete ReeQ
  source tree, VisDial data, or upstream weights are redistributed here.

The attribution above is not a claim that this repository's license covers
third-party datasets, pretrained weights, or any omitted upstream code.
