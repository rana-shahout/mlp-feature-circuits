# Predicting one greedy token from layer 13

[All studies](../../README.md)

**SmolLM2-135M · TinyStories · Offline classification** · Completed 2026-12-21 UTC · Five paired replicas · Mean ± sample SD

Direct prediction estimates the known greedy token. The primary task predicts the first unknown token after that emission. Screening uses one seed. Confirmation shows sample SD across five paired fits on common validation stories. Repeated frequency estimates are deterministic.

TEST remains sealed for this study.

- Source run `20261221t200748z-6b7bd6d3-f6a0-482a-af51-60c5bbba34d2` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/03c13d8d3cfc80873a400ec0afb02576d4b15e60) `03c13d8d3cfc80873a400ec0afb02576d4b15e60`
- [Configuration `sd1-layer13-token-trees`](https://github.com/rana-shahout/mlp-feature-circuits/blob/03c13d8d3cfc80873a400ec0afb02576d4b15e60/configs/framework/sd1-layer13-token-trees.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/03c13d8d3cfc80873a400ec0afb02576d4b15e60/src/framework/direction1/sd1/report.py)

### Development agreement by realized tree size

![Development agreement by realized tree size](tree-size.png)

### Locked comparisons on fresh stories

![Locked comparisons on fresh stories](comparisons.png)

### Top-one agreement and top-five coverage

![Top-one agreement and top-five coverage](coverage.png)

<!-- managed-research-gallery {"date": "2026-12-21", "images": {"comparisons.png": "bd9ee44225aeb5a368aedc638445a7e7af26b844cdfbf0edbe11377f90eb2861", "coverage.png": "078e1c90b5a8e64ff9ed3cad5fd367764b151f924514317c408245568d2ccfcb", "tree-size.png": "d035f23f93b41aef62bc7633b4510d520790efffed13090f0e3172e1862cf704"}, "protocol": "sd1-layer13-token-trees", "run": "20261221t200748z-6b7bd6d3-f6a0-482a-af51-60c5bbba34d2", "sha": "03c13d8d3cfc80873a400ec0afb02576d4b15e60"} -->
