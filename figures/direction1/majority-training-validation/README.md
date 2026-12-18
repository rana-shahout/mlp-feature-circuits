# Training and width validation

[All studies](../../README.md)

**Recursive Majority T2** · Completed 2026-12-18 UTC · Five paired replicas · Mean ± sample SD

Ground truth only. Matched RAW and Oracle L1 fits require four of five fresh seeds. RAW perfection is validation only. L1 perfection includes all 512 inputs. The historical width 43 came from seven deletions and refits. Phase 2 used shorter scratch training.

TEST remains sealed for this study.

- Source run `20261217t232802z-6e4f0bc2-f11d-4744-a7b5-f43393c181d7` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/767d580955bc3358302d18c0706961003fe21a02) `767d580955bc3358302d18c0706961003fe21a02`
- [Configuration `majority-training-validation`](https://github.com/rana-shahout/mlp-feature-circuits/blob/767d580955bc3358302d18c0706961003fe21a02/configs/framework/majority-training-validation.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/767d580955bc3358302d18c0706961003fe21a02/src/framework/direction1/majority_validation/report.py)

### Accuracy Width

![Accuracy Width](accuracy-width.png)

### Convergence

![Convergence](convergence.png)

### Minimum Width

![Minimum Width](minimum-width.png)

### Exact Controls

![Exact Controls](exact-controls.png)

### Raw Discrepancy

![Raw Discrepancy](raw-discrepancy.png)

<!-- managed-research-gallery {"date": "2026-12-18", "images": {"accuracy-width.png": "7a571896b7ef624b293023e04456601b040b3179319bb8775b0e57e9f1d16b3e", "convergence.png": "2fcaa8eea9edf5698f4ffd77a176d5b8e8ac5f9c83cc0ebfb2fb8e3133d4cbfd", "exact-controls.png": "59a9b09c1339b868d90ab116f6a13925ccd526cd944301320a85049d806c3569", "minimum-width.png": "db59a6447b93658fc2b0275ba0eca77572a01a2125dbf4bdc4f3b81fdf3de29e", "raw-discrepancy.png": "15abe67ab4b556b8108d06885646db63c4dbc4e0f65eeee55ea7a0bdf1faee0e"}, "protocol": "majority-training-validation", "run": "20261217t232802z-6e4f0bc2-f11d-4744-a7b5-f43393c181d7", "sha": "767d580955bc3358302d18c0706961003fe21a02"} -->
