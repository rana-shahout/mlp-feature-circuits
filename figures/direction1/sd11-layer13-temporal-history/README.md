# Does feature history help predict one unknown token?

[All studies](../../README.md)

**SmolLM2-135M · TinyStories · Layer 13** · Completed 2026-12-22 UTC · Five paired replicas · Mean ± sample SD

Development screens six history lengths. Confirmation uses five paired fits on fresh stories. Agreement measures the dense greedy prediction after the known emission.

TEST remains sealed for this study.

- Source run `20261222t010403z-3436e780-277c-4c4b-9525-65fcf17aa2be` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/f4e662dce245e658b7d543b3b56681fba7ed1a04) `f4e662dce245e658b7d543b3b56681fba7ed1a04`
- [Configuration `sd11-layer13-temporal-history`](https://github.com/rana-shahout/mlp-feature-circuits/blob/f4e662dce245e658b7d543b3b56681fba7ed1a04/configs/framework/sd11-layer13-temporal-history.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/f4e662dce245e658b7d543b3b56681fba7ed1a04/src/framework/direction1/sd11/report.py)

### Development agreement by history length

![Development agreement by history length](history-length.png)

### Locked comparisons on fresh stories

![Locked comparisons on fresh stories](comparisons.png)

### Changes relative to token history

![Changes relative to token history](corrections.png)

<!-- managed-research-gallery {"date": "2026-12-22", "images": {"comparisons.png": "6e2415968dcfb6251e5e51a51aaff52ccb03874cedd14d5028aec6cfe8315e03", "corrections.png": "9796ff2d9a33bcafd0da8862c62ea207089a95d00841cabd39676960f28e963b", "history-length.png": "38befb8d361baf776f9e2308050dd29dccc8105d11b3197147e4ca5e2eee706c"}, "protocol": "sd11-layer13-temporal-history", "run": "20261222t010403z-3436e780-277c-4c4b-9525-65fcf17aa2be", "sha": "f4e662dce245e658b7d543b3b56681fba7ed1a04"} -->
