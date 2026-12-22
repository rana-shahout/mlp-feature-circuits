# Can one scorer rank candidates and screen the original proposal?

[All studies](../../README.md)

**Frozen SmolLM2-135M · TinyStories · Layer 13** · Completed 2026-12-22 UTC · Five paired replicas · Mean ± sample SD

Each scorer evaluates ten proposals. Five paired seeds share fresh validation stories. Offline agreement and precision measure different decisions. Dense verification remains necessary.

TEST remains sealed for this study.

- Source run `20261222t153213z-56283c7a-592e-46a7-88f4-59ab081b34e5` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/363757096ab9756110a7f6ceaf78237d2d0bf141) `363757096ab9756110a7f6ceaf78237d2d0bf141`
- [Configuration `sd13-layer13-candidate-scoring`](https://github.com/rana-shahout/mlp-feature-circuits/blob/363757096ab9756110a7f6ceaf78237d2d0bf141/configs/framework/sd13-layer13-candidate-scoring.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/363757096ab9756110a7f6ceaf78237d2d0bf141/src/framework/direction1/sd13/report.py)

### Reranking agreement

![Reranking agreement](reranking.png)

### Screening precision and correct drafts lost

![Screening precision and correct drafts lost](verifier.png)

### Paired dictionary and candidate identity effects

![Paired dictionary and candidate identity effects](paired.png)

<!-- managed-research-gallery {"date": "2026-12-22", "images": {"paired.png": "facc180f9f87f3dec6020ecbb0bea38fee74d9fa4fbb5af03eb717e93de37490", "reranking.png": "63c7cae90c15b38b45bcb55f96588806ffcd74df8feec1b63ca7f3b071a27964", "verifier.png": "401198e226d8f6e3e14ddef3d5f8f2cc3f09a1d0968a741124e31e5d6bf9b5ba"}, "protocol": "sd13-layer13-candidate-scoring", "run": "20261222t153213z-56283c7a-592e-46a7-88f4-59ab081b34e5", "sha": "363757096ab9756110a7f6ceaf78237d2d0bf141"} -->
