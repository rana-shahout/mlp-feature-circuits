# Replacing SmolLM2’s layer 13 MLP

[All studies](../../README.md)

**TinyStories · Zero-based layer 13 only** · Completed 2026-12-21 UTC · Five paired replicas · Mean ± sample SD

All predictors estimate the original 576-dimensional MLP output before residual addition. Validation uses 3,125 fresh stories. Error bars show sample SD across five paired seeds. CART uses the same 8,192 FIT positions across representations. The example uses the first seed.

TEST remains sealed for this study.

- Source run `20261221t153824z-a2efbb77-ee35-4714-9b84-dbd888f6235d` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/98e9959d66a053e5d0f17db8728ae782f17b9c90) `98e9959d66a053e5d0f17db8728ae782f17b9c90`
- [Configuration `transformer-local-mlp-l13`](https://github.com/rana-shahout/mlp-feature-circuits/blob/98e9959d66a053e5d0f17db8728ae782f17b9c90/configs/framework/transformer-local-mlp-l13.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/98e9959d66a053e5d0f17db8728ae782f17b9c90/src/framework/direction1/local13/report.py)

### Linear reconstruction of the write

![Linear reconstruction of the write](feature-quality.png)

### Vector CART by realized size

![Vector CART by realized size](decision-trees.png)

### ReLU readouts by hidden width

![ReLU readouts by hidden width](small-mlps.png)

### Next-token accuracy after replacement

![Next-token accuracy after replacement](replacement.png)

### An eight-leaf TC tree and a real decision path

![An eight-leaf TC tree and a real decision path](tree-trace.png)

### Five local TC features and ablations

![Five local TC features and ablations](feature-table.png)

<!-- managed-research-gallery {"date": "2026-12-21", "images": {"decision-trees.png": "83f36cc897a7ca4233c6593bdb8bafd23f2100cf76a92d6685ed1ba00aaf625b", "feature-quality.png": "3918242192de58a7c84c050fb49be3f621c295cc705da8fa49cfdc3220fcc452", "feature-table.png": "179bb9e701e5334480772a165b6b376713f6d918fb18a938bc950d4efc0be177", "replacement.png": "4d8f6d0581eb4288a7fde420410396903a56c4f15a163c36b1ede955e47f36e7", "small-mlps.png": "c32c1bd456aca3707b4b3cbc86c20c0f49ec0ba50cf67ac7f28edbff25f7fb8e", "tree-trace.png": "95f518dba2c76617f4dcf107e9576faca020a1cf4f00b660804f1ac08b03bede"}, "protocol": "transformer-local-mlp-l13", "run": "20261221t153824z-a2efbb77-ee35-4714-9b84-dbd888f6235d", "sha": "98e9959d66a053e5d0f17db8728ae782f17b9c90"} -->
