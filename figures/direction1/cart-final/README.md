# Final-output CART

[All studies](../../README.md)

**Signed DNF and MNIST** · Completed 2026-12-13 UTC · Five paired replicas · Mean ± sample SD

JOINT reconstructs the selected input and predicts teacher probabilities (softmax of the final logits at temperature 1). JOINT_logits reconstructs the same input and predicts the logits directly. Each uses two affine heads on one code. CART always predicts logits. Accuracy uses true labels. Agreement uses the teacher’s class.

**x** is the raw input. **h1** is the frozen first layer’s output after ReLU. Raw CART splits on that site directly. The other trees use only dictionary codes. SAE reconstructs the site, TC predicts the final untransformed teacher output, and output-aware SAE also penalizes output error through the remaining teacher. Deployment at h1 retains the teacher prefix. Node counts exclude feature extraction.

NMSE divides mean squared output error by the mean coordinate variance of the target on FIT. Depth caps and leaf limits are independent sweeps. ∞ means unrestricted.

These exploratory results use previously evaluated test data.

- Source run `20261213t171038z-ec377235-4650-42c0-8c15-82cfb24e57da` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/7aae4bec393ab167220d250262557b7f1d6cc2ae) `7aae4bec393ab167220d250262557b7f1d6cc2ae`
- [Configuration `cart-joint-final-v1`](https://github.com/rana-shahout/mlp-feature-circuits/blob/7aae4bec393ab167220d250262557b7f1d6cc2ae/configs/framework/cart-joint-final-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/7aae4bec393ab167220d250262557b7f1d6cc2ae/src/framework/direction1/cart/joint_report.py)

### Task accuracy by permitted depth

![Task accuracy by permitted depth](depth-accuracy.png)

### Teacher NMSE by permitted depth

![Teacher NMSE by permitted depth](depth-nmse.png)

### Task accuracy by realized depth

![Task accuracy by realized depth](realized-depth-performance.png)

### Total nodes by permitted depth

![Total nodes by permitted depth](depth-nodes.png)

### Task accuracy by actual nodes in the leaf sweep

![Task accuracy by actual nodes in the leaf sweep](nodes-accuracy.png)

### Teacher NMSE by actual nodes in the leaf sweep

![Teacher NMSE by actual nodes in the leaf sweep](nodes-nmse.png)

<!-- managed-research-gallery {"date": "2026-12-13", "images": {"depth-accuracy.png": "9806b60df8091612d67ff8fbb24341ee1e91402d5e09b477e1f314409e69c455", "depth-nmse.png": "742be301fb921a1c0685ab5fc71b3d93531dfb84c53760f3ffeedf97104a0381", "depth-nodes.png": "2855254928029a7bce50ca4319804e8bd331edc388b72fdbeac37facce868a1d", "nodes-accuracy.png": "7dc3462daad844f4c7b248a8ea60bc2f1360d17a3ac6a71840810a81f20c5dc1", "nodes-nmse.png": "37f26486a0d136e6d12a09efdb2352bc96bfc7c848afbac24ff7f6c02476b200", "realized-depth-performance.png": "93410e87ded8036ca1054bd08038cfff96e0e0e6b48142b9236e6cf37cf8a47d"}, "protocol": "cart-joint-final-v1", "run": "20261213t171038z-ec377235-4650-42c0-8c15-82cfb24e57da", "sha": "7aae4bec393ab167220d250262557b7f1d6cc2ae"} -->
