# Decoder versus CART

[All studies](../../README.md)

**DNF, MNIST, absolute value and recursive majority** · Completed 2026-12-14 UTC · Five paired replicas · Mean ± sample SD

Native heads use the trained affine map. Reconstruction keeps the teacher suffix. Absolute JOINT regresses continuous teacher outputs. Function error uses |x|. For classification, JOINT reconstructs the selected input and predicts teacher probabilities (softmax of the final logits at temperature 1). JOINT_logits reconstructs the same input and predicts the logits directly. Each uses two affine heads on one code. CART always predicts logits. Accuracy uses true labels. Agreement uses the teacher’s class. **x** is the raw input. **h1** is the frozen first layer’s output after ReLU. Raw CART splits on that site directly. The other trees use only dictionary codes. SAE reconstructs the site, TC predicts the final untransformed teacher output, and output-aware SAE also penalizes output error through the remaining teacher. Deployment at h1 retains the teacher prefix. Node counts exclude feature extraction.

NMSE divides mean squared output error by the mean coordinate variance of the target on FIT. Depth caps and leaf limits are independent sweeps. ∞ means unrestricted.

These exploratory results use previously evaluated test data.

- Source run `20261214t161359z-0d4bf8d9-79f4-4745-8b52-485ddd7a5b63` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/9543052d2afbce8972802ec735d093faa53781d4) `9543052d2afbce8972802ec735d093faa53781d4`
- [Configuration `decoder-check-v1`](https://github.com/rana-shahout/mlp-feature-circuits/blob/9543052d2afbce8972802ec735d093faa53781d4/configs/framework/decoder-check-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/9543052d2afbce8972802ec735d093faa53781d4/src/framework/direction1/cart/decoder_check.py)

### dnf · native head, reconstruction and selected CART

![dnf · native head, reconstruction and selected CART](dnf.png)

### mnist · native head, reconstruction and selected CART

![mnist · native head, reconstruction and selected CART](mnist.png)

### absolute-value · native head, reconstruction and selected CART

![absolute-value · native head, reconstruction and selected CART](absolute-value.png)

### recursive-majority · native head, reconstruction and selected CART

![recursive-majority · native head, reconstruction and selected CART](recursive-majority.png)

<!-- managed-research-gallery {"date": "2026-12-14", "images": {"absolute-value.png": "447c12c515280dd943ac5a9c0104c5e80777b6ce6ea06e8eed809baabb08d30e", "dnf.png": "1c680316048c4a672f4d4da884e2f3f4cbc149243e47ba05f8ca3c7083e294fc", "mnist.png": "a06b30be142451449d53194dd3a6307a6e731705c365ce2a7a03cc4d702b66f1", "recursive-majority.png": "129cc56f928dc2bf4625dc957f217e0366887c12dcbcc78b855e6caec0dbf6dc"}, "protocol": "decoder-check-v1", "run": "20261214t161359z-0d4bf8d9-79f4-4745-8b52-485ddd7a5b63", "sha": "9543052d2afbce8972802ec735d093faa53781d4"} -->
