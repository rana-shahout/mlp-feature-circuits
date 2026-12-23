# Can drafter activations identify incorrect proposals?

[All studies](../../README.md)

**TinyStories · SmolLM2-135M drafts, SmolLM2-1.7B accepts or corrects** · Completed 2026-12-23 UTC · Five paired replicas · Mean ± sample SD

Greedy drafts of up to four tokens. Token metrics include the first mismatch. Thresholds target 95% retention on separate calibration documents. Fixed rounds give offline diagnostics only.

TEST remains sealed for this study.

- Source run `20261223t153301z-29103680-e25f-4e84-9b89-6ca2aa2ff936` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/402d89142db85fe87972c62cd718caeea1dfe2b3) `402d89142db85fe87972c62cd718caeea1dfe2b3`
- [Configuration `sdv1-transformer-raw`](https://github.com/rana-shahout/mlp-feature-circuits/blob/402d89142db85fe87972c62cd718caeea1dfe2b3/configs/framework/sdv1-transformer-raw.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/402d89142db85fe87972c62cd718caeea1dfe2b3/src/framework/direction1/sdv1/report.py)

### Ungated agreement and accepted length

![Ungated agreement and accepted length](agreement.png)

### Direct verification at high retention

![Direct verification at high retention](filtering.png)

<!-- managed-research-gallery {"date": "2026-12-23", "images": {"agreement.png": "fd09d80dc2e0127d6f4b28216fbcfd96a6fc2f63eb7db2ae64431b028b71a3bc", "filtering.png": "0ce14c4534690a9875764df9fd85c006606016a41189b0b42660f818b427ac5a"}, "protocol": "sdv1-transformer-raw", "run": "20261223t153301z-29103680-e25f-4e84-9b89-6ca2aa2ff936", "sha": "402d89142db85fe87972c62cd718caeea1dfe2b3"} -->
