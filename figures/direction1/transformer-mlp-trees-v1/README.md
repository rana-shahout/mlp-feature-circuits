# True next-token exits across 30 layers

[All studies](../../README.md)

**SmolLM2-135M on TinyStories** · Completed 2026-12-19 UTC · Five paired replicas · Mean ± sample SD

The actual normalized MLP input predicts the next observed token among 49,152 classes. One common setting must reach full accuracy minus 1, 2 or 5 points on four seeds. Fixed panels use dense width 32, hidden width 32 and 64-leaf CART unless varied. Latency is a batch-one microbenchmark on a single sequence. TEST stayed sealed.

TEST remains sealed for this study.

- Source run `20261219t003604z-8add04b1-99ef-492a-8437-cfc75e98d8cc` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/45c50b79880881a4f74f870dd250a00558a08f65) `45c50b79880881a4f74f870dd250a00558a08f65`
- [Configuration `transformer-mlp-trees-v1`](https://github.com/rana-shahout/mlp-feature-circuits/blob/45c50b79880881a4f74f870dd250a00558a08f65/configs/framework/transformer-mlp-trees-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/45c50b79880881a4f74f870dd250a00558a08f65/src/framework/direction1/exit6/report.py)

### Next-token accuracy

![Next-token accuracy](layer-accuracy.png)

### Paired difference from direct MLP

![Paired difference from direct MLP](feature-mlp.png)

### CART size

![CART size](tree-size.png)

### Hidden width

![Hidden width](mlp-width.png)

### Paired difference from joint fit

![Paired difference from joint fit](matched-architecture.png)

### Complete cost

![Complete cost](total-cost.png)

### Affine versus nonlinear

![Affine versus nonlinear](linear-nonlinear.png)

### Vocabulary coverage

![Vocabulary coverage](coverage.png)

### Complete latency

![Complete latency](latency.png)

### Cost components

![Cost components](breakdown.png)

<!-- managed-research-gallery {"date": "2026-12-19", "images": {"breakdown.png": "b866b403c033dadb7220fc46494c0ad644dd0e0b17b0294ed1ca742eacf2974c", "coverage.png": "34c3fa53d90e80bd12ce0f2ec00f0e27a60b638dc12ff78f86bd67627e6cf94b", "feature-mlp.png": "a8fb00fe3fbe0e6bb169c36636c258c4b7857729b4ca0df0a0e456ffc74e697e", "latency.png": "e873ef2ae5d053b47e70e29141db3707db61298f5e607243870561df49155a86", "layer-accuracy.png": "b22c2d91b374a78148e93e33a9848c0f477218fa13aa506eacf0bf8e1e0fa08d", "linear-nonlinear.png": "a733c14ae3065c6d0a8eb6d0a42802de359651e9fbe9bda79d1b9b88c88706a5", "matched-architecture.png": "2d94f3855816565fc38fc43a9a9de01b449bdad45d19b2077650a96a2cda770a", "mlp-width.png": "036b83a5413e9bc1c85b4fd04a98760c2a5808fe7de00c5dbd908ca94aa3a1a0", "total-cost.png": "5309acc8d263fd3a4fce9e7807e6673c63dc1349342059a2850ade3b5fb22c16", "tree-size.png": "d4f06c0a8ec2fc947d503014ebe16a631bf9dfce8fc0308d1710fda63e8468da"}, "protocol": "transformer-mlp-trees-v1", "run": "20261219t003604z-8add04b1-99ef-492a-8437-cfc75e98d8cc", "sha": "45c50b79880881a4f74f870dd250a00558a08f65"} -->
