# Can one frozen layer 13 representation serve several binary programs?

[All studies](../../README.md)

**SmolLM2-135M · TinyStories · Historical FIT documents** · Completed 2026-12-23 UTC · Five paired replicas · Mean ± sample SD

Exploratory pilot on three document-disjoint subsets. Each point summarizes five paired seeds. The verification cutoff targets 90% recall on tune. Reuse accuracy gives equal weight to four cells.

TEST remains sealed for this study.

- Source run `20261223t032425z-293b1f88-c46a-4786-aed9-5944b0ca4ea5` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/509a964ffca34e7e78aaee4bf4632643db727374) `509a964ffca34e7e78aaee4bf4632643db727374`
- [Configuration `vr1-verification-reuse`](https://github.com/rana-shahout/mlp-feature-circuits/blob/509a964ffca34e7e78aaee4bf4632643db727374/configs/framework/vr1-verification-reuse.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/509a964ffca34e7e78aaee4bf4632643db727374/src/framework/direction1/vr1/report.py)

### Dedicated verification of the first draft

![Dedicated verification of the first draft](verifier.png)

### Three new programs on each frozen representation

![Three new programs on each frozen representation](reuse.png)

<!-- managed-research-gallery {"date": "2026-12-23", "images": {"reuse.png": "1212b7d78aff2b95f22f1489caf583c362b94ceaedf6d810513d8da978c5302f", "verifier.png": "fb9b95ac4e88d3167f256a82000296e93adf7259c0c9bccf648b072e1db2cd43"}, "protocol": "vr1-verification-reuse", "run": "20261223t032425z-293b1f88-c46a-4786-aed9-5944b0ca4ea5", "sha": "509a964ffca34e7e78aaee4bf4632643db727374"} -->
