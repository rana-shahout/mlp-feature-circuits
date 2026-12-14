# Frozen features and small MLPs

[All studies](../../README.md)

**DNF, MNIST and recursive majority (T4)** · Completed 2026-12-14 UTC · Five paired replicas · Mean ± sample SD

Each student G predicts full teacher logits from raw inputs (x), the first post-ReLU activation (h1), or a single frozen dictionary at that site. SAE reconstructs, TC predicts logits, OA also preserves the remaining teacher output. JOINT reconstructs and regresses softmax probabilities. JOINT_logits reconstructs and predicts logits. Native probability heads have no logit NMSE. Accuracy uses task labels. NMSE divides squared vector error by summed FIT logit variance. Total MACs include the prefix and dense encoder. Only development-shortlisted students appear. Teacher and dictionary variation are paired for T4. DNF and MNIST each share one teacher. TEST is exploratory.

These exploratory results use previously evaluated test data.

- Source run `20261214t181058z-640144cb-47cd-4ca5-972e-39d4d1a81067` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/0de19c49aff01fabf2d9ae420ad42ea9119579db) `0de19c49aff01fabf2d9ae420ad42ea9119579db`
- [Configuration `feature-mlp-distillation-v1`](https://github.com/rana-shahout/mlp-feature-circuits/blob/0de19c49aff01fabf2d9ae420ad42ea9119579db/configs/framework/feature-mlp-distillation-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/0de19c49aff01fabf2d9ae420ad42ea9119579db/src/framework/direction1/feature_distillation/report.py)

### Task accuracy versus student parameters

![Task accuracy versus student parameters](accuracy-g.png)

### Logit NMSE versus student parameters

![Logit NMSE versus student parameters](nmse-g.png)

### Logit NMSE versus total dense MACs

![Logit NMSE versus total dense MACs](nmse-total.png)

<!-- managed-research-gallery {"date": "2026-12-14", "images": {"accuracy-g.png": "8d55a65ac4426ea1a512b6ca2863e46031f1eb58aa3c61147fd257da27ca7fc6", "nmse-g.png": "ded47b610061cb232e476e0dd6e40d0770ea6d00bf74adf23e8f41ef63f6f977", "nmse-total.png": "9737541c6eaaa5f4fc8e979ad98f378258a616814c54ce676a2f88ce31a83ef5"}, "protocol": "feature-mlp-distillation-v1", "run": "20261214t181058z-640144cb-47cd-4ca5-972e-39d4d1a81067", "sha": "0de19c49aff01fabf2d9ae420ad42ea9119579db"} -->
