# Where do features simplify candidate scoring?

[All studies](../../README.md)

**Frozen SmolLM2-135M · TinyStories · Independent activation sites** · Completed 2026-12-23 UTC · Five paired replicas · Mean ± sample SD

Targets are 53% greedy agreement and 74% precision when forwarding half the original drafts. Confirmation requires four of five paired fits at a common width. Screening uses one development seed.

TEST remains sealed for this study.

- Source run `20261222t204318z-cb43b002-6aad-4669-bb5b-6d1925ec7d1d` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/f84ff31bb14e3f44ace42f57bb15ada7e8f986fc) `f84ff31bb14e3f44ace42f57bb15ada7e8f986fc`
- [Configuration `sd14-layer-width-scoring`](https://github.com/rana-shahout/mlp-feature-circuits/blob/f84ff31bb14e3f44ace42f57bb15ada7e8f986fc/configs/framework/sd14-layer-width-scoring.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/f84ff31bb14e3f44ace42f57bb15ada7e8f986fc/src/framework/direction1/sd14/report.py)

### Greedy agreement by downstream width

![Greedy agreement by downstream width](reranking.png)

### Precision at half forwarding by downstream width

![Precision at half forwarding by downstream width](verifier.png)

<!-- managed-research-gallery {"date": "2026-12-23", "images": {"reranking.png": "9d73a2a0ca3e6744185a9f0f553c65fb4031f69b73ccdf8a158b8cc42db8083b", "verifier.png": "44cd28e2f622e029be17bdc11d8cecb57482d7f0c87f79d3aa23eb145f88c38e"}, "protocol": "sd14-layer-width-scoring", "run": "20261222t204318z-cb43b002-6aad-4669-bb5b-6d1925ec7d1d", "sha": "f84ff31bb14e3f44ace42f57bb15ada7e8f986fc"} -->
