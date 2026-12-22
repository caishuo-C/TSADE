# VisDial / ReeQ patches

The two **alternative** patches here add TSADE's training reward to the
[ReeQ (Entity_Questioner)](https://github.com/zd11024/Entity_Questioner)
research implementation. They target exactly upstream commit
`90854efc45ad0649771bb5fe75603b53ff1e61aa` and touch only `train.py`
and four shell entry-point scripts (removing their dangling final `\`). No
complete ReeQ source, dataset, feature file, or checkpoint is redistributed.

- [`patches/tsade-with-ro.patch`](patches/tsade-with-ro.patch): adds the
  candidate-splitting reward (`0.01`) and the batch top-1 success-rate term
  (`0.05`) to the upstream RL feature-improvement reward.
- [`patches/tsade-without-ro.patch`](patches/tsade-without-ro.patch): uses
  the same candidate-splitting term and a per-example rank-shaped term
  (`0.05 * (1 - rank / batch_size)`) instead of the batch top-1 term.

Both variants retain ReeQ's base reward. The labels *with/without `r_o`*
refer to the additional task-success component, not to removal of the
upstream feature-improvement reward. The patches also replace an upstream
`prevGues` typo and use the current batch size and tensor device; these are
portability/correctness adjustments to the original supplement, not claims
of new experimentally validated results.

## Apply one patch

Run from a directory containing the cloned TSADE repository:

```sh
git clone https://github.com/zd11024/Entity_Questioner.git reeq-tsade
cd reeq-tsade
git checkout 90854efc45ad0649771bb5fe75603b53ff1e61aa
git apply --check ../TSADE/visdial/patches/tsade-with-ro.patch
git apply ../TSADE/visdial/patches/tsade-with-ro.patch
```

For the other reward, substitute `tsade-without-ro.patch` in **both** commands
on a clean checkout. Do not apply both patches to the same working tree.

## Training prerequisites

Follow ReeQ's own README and scripts for its preprocessed VisDial data,
retrieved entities/candidate-image files, A-Bot, Guesser, and Q-Bot
checkpoints. Obtain these separately from their providers. Upstream lists
Python 3.6 / PyTorch 1.4.0 in its README but pins PyTorch 1.6.0 in
`requirements.txt`; this conflict is not resolved or tested by TSADE.

Once all upstream prerequisites are in place, ReeQ's RL entry point is:

```sh
sh scripts/train_rl.sh "$(pwd)" tsade-run \
  /path/to/guesser-checkpoint /path/to/abot-checkpoint \
  /path/to/qbot-checkpoint
```

The upstream option defaults to `-trainMode rl-full-QAf`. The new reward
is used only in that mode's RL rounds. Input data, checkpoints, hardware,
training logs and exact paper metrics were not verified with this release;
applying and parsing a patch alone does not demonstrate reproducibility.
