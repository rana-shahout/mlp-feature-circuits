# MLP feature circuits

**[Research dashboard](DASHBOARD.md) · [Latest figures](figures/README.md) · [Team and recovery](TEAM.md)**

Use main for all new work. On Engaging open `research-workspace/INDEX.md` in VS Code for live registrations, reviewed studies, paper figures and the historical audit.

## Historical dictionary workflow

The original Direction 1 dictionary workflow was **Dictionary Learning v3**.
It studies dictionary quality on frozen DNF and Digits8x8 teachers using FIT
and SELECT. No sparse setting met all three-seed readiness criteria.

Start with the [dictionary-learning guide](DICTIONARY_LEARNING.md) for the
objectives, training and checkpoint loading. On Engaging, activate the
research environment with `source setup.sh` and open `results/INDEX.md` after
running `bash scripts/init-results.sh` once per checkout. The index links both
v3 reports, saved checkpoints and historical results.

[AGENTS.md](AGENTS.md) describes the Engaging environment and Slurm workflow.
[SPEC.md](SPEC.md) retains the shared-teacher framework specification.

## Historical workflows

- [Direction 1 final-logit tree experiments](docs/framework/direction1.md)
- [Controlled dictionary sensitivity](docs/framework/sensitivity.md)
- [Dictionary Learning v2](docs/archive/dictionary-learning-v2.md)
- [Stage 0 and Stage 1 setup and experiments](https://github.com/rana-shahout/mlp-feature-circuits/blob/7754a680ecf6b70407dac541017fa373234bd576/README.md)
