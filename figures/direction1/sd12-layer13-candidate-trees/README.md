# Can layer 13 features select or screen a draft token?

[All studies](../../README.md)

**SmolLM2-135M · TinyStories · Offline greedy proposals** · Completed 2026-12-22 UTC · Five paired replicas · Mean ± sample SD

Development compares nested token lists. Confirmation uses five paired fits on fresh stories. Precision is measured at equal forwarding rates. Every forwarded draft still requires dense verification.

TEST remains sealed for this study.

- Source run `20261222t035908z-f9aefd20-dd29-4487-abc6-1aebce27fb12` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/4125954b94c042c9dc95a6eb24255d9da09ca382) `4125954b94c042c9dc95a6eb24255d9da09ca382`
- [Configuration `sd12-layer13-candidate-trees`](https://github.com/rana-shahout/mlp-feature-circuits/blob/4125954b94c042c9dc95a6eb24255d9da09ca382/configs/framework/sd12-layer13-candidate-trees.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/4125954b94c042c9dc95a6eb24255d9da09ca382/src/framework/direction1/sd12/report.py)

### Candidate coverage and ranking on SCREEN

![Candidate coverage and ranking on SCREEN](coverage.png)

### Locked reranking comparisons on fresh stories

![Locked reranking comparisons on fresh stories](reranking.png)

### Verifier precision and correct proposals lost

![Verifier precision and correct proposals lost](verifier.png)

<!-- managed-research-gallery {"date": "2026-12-22", "images": {"coverage.png": "10e717726b64400511ea2986a6070d716f02e0475b0afbed3c864501250c5dc1", "reranking.png": "be6d71e1a5455e1d9a4f6d46d0c81e62e647d62569172ddf3d77914e76e90e86", "verifier.png": "c6553565e1642d37efd32e03d8a381adb4d15651c3fec1d57765e24097b4fcee"}, "protocol": "sd12-layer13-candidate-trees", "run": "20261222t035908z-f9aefd20-dd29-4487-abc6-1aebce27fb12", "sha": "4125954b94c042c9dc95a6eb24255d9da09ca382"} -->
