# Local replacement

[All studies](../../README.md)

**Signed DNF** · Completed 2026-12-12 UTC · Five paired replicas · Mean ± sample SD

The dictionary reads raw **x**. SAE and the JOINT variants reconstruct x, then the frozen first affine layer and ReLU produce **h1** for the original output layer. JOINT_pre additionally predicts signed first-layer preactivations, JOINT_post predicts h1, and JOINT_three predicts both in parallel with half weight each. TC predicts h1 directly and has one checkpoint per seed.

The horizontal axis measures certified zeros in the induced first-layer matrix. Clause recovery averages held-out correlations over 12 clauses with feature matches fixed on SELECT. Accuracy uses DNF labels. F is one minus squared intervention response error divided by teacher response energy across clause-changing and control pairs.

These exploratory results use previously evaluated test data.

- Source run `20261212t022805z-b5a9db70-d967-4974-8f52-0f09a674a233` on `dnf-local-replacement`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/888fd9cc6b986656d41d8004a00eb2fe3e845daa) `888fd9cc6b986656d41d8004a00eb2fe3e845daa`
- [Configuration `dnf-joint-variants`](https://github.com/rana-shahout/mlp-feature-circuits/blob/888fd9cc6b986656d41d8004a00eb2fe3e845daa/configs/framework/dnf-joint-variants.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/888fd9cc6b986656d41d8004a00eb2fe3e845daa/src/framework/direction2/dnf_joint/report.py)

### Mean held-out clause correlation

![Mean held-out clause correlation](01-interpretability.png)

### DNF test accuracy

![DNF test accuracy](02-accuracy.png)

### Intervention response score F

![Intervention response score F](03-faithfulness.png)

<!-- managed-research-gallery {"date": "2026-12-12", "images": {"01-interpretability.png": "ee0a0e8d945cbda8317978f2d87cf7c5809e32cc70d959be221f8ae00f0d3ce8", "02-accuracy.png": "65abd4ba81ac161b5aa42522182cafe70bb52fe53abb1d79828debd347dc8a03", "03-faithfulness.png": "ba72417beb2b25110b95496b771f2f5c1111aee0c73daf798fac033c77b89a85"}, "protocol": "dnf-joint-variants", "run": "20261212t022805z-b5a9db70-d967-4974-8f52-0f09a674a233", "sha": "888fd9cc6b986656d41d8004a00eb2fe3e845daa"} -->
