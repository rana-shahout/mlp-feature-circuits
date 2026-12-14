# Vector regression and majority CART

[All studies](../../README.md)

**Absolute value and recursive majority** · Completed 2026-12-14 UTC · Five paired replicas · Mean ± sample SD

For **absolute value**, JOINT reconstructs the site and predicts the continuous 64-coordinate teacher output. The output activation is identity, so there is one JOINT. Function NMSE uses |x| as the target. Teacher NMSE uses the frozen MLP. Forest curves use 8, 32 and 128 trees. Nodes and split tests sum over all trees.

For **recursive majority**, JOINT reconstructs the selected input and predicts teacher probabilities (softmax of the final logits at temperature 1). JOINT_logits reconstructs the same input and predicts the logits directly. Each uses two affine heads on one code. CART always predicts logits. Accuracy uses true labels. Agreement uses the teacher’s class. Each replica has its own teacher.

**x** is the raw input. **h1** is the frozen first layer’s output after ReLU. Raw CART splits on that site directly. The other trees use only dictionary codes. SAE reconstructs the site, TC predicts the final untransformed teacher output, and output-aware SAE also penalizes output error through the remaining teacher. Deployment at h1 retains the teacher prefix. Node counts exclude feature extraction.

NMSE divides mean squared output error by the mean coordinate variance of the target on FIT. Depth caps and leaf limits are independent sweeps. ∞ means unrestricted.

These exploratory results use previously evaluated test data.

- Source run `20261214t031227z-6d834e3e-9b07-4ae2-99fc-7fe9ae80e678` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/b4c450d7631297ce7f7b47065739d754ed00cf30) `b4c450d7631297ce7f7b47065739d754ed00cf30`
- [Configuration `cart-vector-majority-v1`](https://github.com/rana-shahout/mlp-feature-circuits/blob/b4c450d7631297ce7f7b47065739d754ed00cf30/configs/framework/cart-vector-majority-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/b4c450d7631297ce7f7b47065739d754ed00cf30/src/framework/direction1/cart/vector_report.py)

### Absolute value · Function NMSE by permitted depth

![Absolute value · Function NMSE by permitted depth](absolute-value-depth-function-nmse.png)

### Absolute value · Teacher NMSE by permitted depth

![Absolute value · Teacher NMSE by permitted depth](absolute-value-depth-nmse.png)

### Absolute value · Function NMSE by realized depth

![Absolute value · Function NMSE by realized depth](absolute-value-realized-depth-performance.png)

### Absolute value · Total nodes by permitted depth

![Absolute value · Total nodes by permitted depth](absolute-value-depth-nodes.png)

### Absolute value · Function NMSE by actual nodes in the leaf sweep

![Absolute value · Function NMSE by actual nodes in the leaf sweep](absolute-value-nodes-function-nmse.png)

### Absolute value · Teacher NMSE by actual nodes in the leaf sweep

![Absolute value · Teacher NMSE by actual nodes in the leaf sweep](absolute-value-nodes-nmse.png)

### Recursive majority · Task accuracy by permitted depth

![Recursive majority · Task accuracy by permitted depth](recursive-majority-depth-accuracy.png)

### Recursive majority · Teacher NMSE by permitted depth

![Recursive majority · Teacher NMSE by permitted depth](recursive-majority-depth-nmse.png)

### Recursive majority · Task accuracy by realized depth

![Recursive majority · Task accuracy by realized depth](recursive-majority-realized-depth-performance.png)

### Recursive majority · Total nodes by permitted depth

![Recursive majority · Total nodes by permitted depth](recursive-majority-depth-nodes.png)

### Recursive majority · Task accuracy by actual nodes in the leaf sweep

![Recursive majority · Task accuracy by actual nodes in the leaf sweep](recursive-majority-nodes-accuracy.png)

### Recursive majority · Teacher NMSE by actual nodes in the leaf sweep

![Recursive majority · Teacher NMSE by actual nodes in the leaf sweep](recursive-majority-nodes-nmse.png)

### Absolute value · CART and forests · teacher NMSE by total nodes

![Absolute value · CART and forests · teacher NMSE by total nodes](absolute-forest-nodes-nmse.png)

### Absolute value · CART and forests · function NMSE by total nodes

![Absolute value · CART and forests · function NMSE by total nodes](absolute-forest-nodes-function-nmse.png)

### Absolute value · CART and forests · teacher NMSE by mean split tests per input

![Absolute value · CART and forests · teacher NMSE by mean split tests per input](absolute-forest-comparisons-mean-nmse.png)

### Absolute value · CART and forests · function NMSE by mean split tests per input

![Absolute value · CART and forests · function NMSE by mean split tests per input](absolute-forest-comparisons-mean-function-nmse.png)

<!-- managed-research-gallery {"date": "2026-12-14", "images": {"absolute-forest-comparisons-mean-function-nmse.png": "108229e7d501c432696349fa4b3992e30d3889ac0bde0e4f18b83c8f5316a69a", "absolute-forest-comparisons-mean-nmse.png": "269fea221aa21d80f753572debebf398495c62c2e898f940c21f42e88ef46568", "absolute-forest-nodes-function-nmse.png": "7eb0ef078df3bbdde418bb79d9a15c9f3d403b5a240039fe22cdec971bf7da6f", "absolute-forest-nodes-nmse.png": "f00937d177f937be6a564d97eefef2866e9804b3e6892b322a99c26f016dea71", "absolute-value-depth-function-nmse.png": "6c778bff7dfd2e0d0e432cb491faec5e931913f3490c5bbe3de3d0b965346bfb", "absolute-value-depth-nmse.png": "794d69c2e7f7bac54b016dd649bb7988b6ecaa78e37c867dd19faab5488112c8", "absolute-value-depth-nodes.png": "d55d6d7e5d06a96d146e12681720e400be286121b1afa62907e3d985822e3717", "absolute-value-nodes-function-nmse.png": "a09d5a17213fb5d213acb5577cb5ffa11a9364032f74d5a9dadef2113294df8f", "absolute-value-nodes-nmse.png": "9a59cbbe7b4451f78f77136d81166f8298cdac3d0acec0832ca7e050546fb40a", "absolute-value-realized-depth-performance.png": "74fa2231773c3fa5130c575e0dedc6ed4f3455810d7300bc643aa4d9a88c8fd7", "recursive-majority-depth-accuracy.png": "774924afe233f9eb0ec5e2d9cda3f840a9c7ffb5a7a38c8091a6e33b6936e457", "recursive-majority-depth-nmse.png": "7b07c223e2a923b9b0752812bf462b60e4ef52aae89ca6b37dc252cc6d916f2f", "recursive-majority-depth-nodes.png": "0d50270cc982683e23634235d8b187a372851e0ed4400d1cf3eadeb0b403cf0a", "recursive-majority-nodes-accuracy.png": "6806a633e104251ea9d33a7abf50085fc9ec602fd5091e860c56c280f919ba2b", "recursive-majority-nodes-nmse.png": "d4f8343e2a964cab0ff34758bb6b82f166cc6bec61e85aeb163cf1721c9df62b", "recursive-majority-realized-depth-performance.png": "3b2d846ee04ef79dbf5acd8cd1eaaa216d360f8feb79c4807dff2dc635fcf687"}, "protocol": "cart-vector-majority-v1", "run": "20261214t031227z-6d834e3e-9b07-4ae2-99fc-7fe9ae80e678", "sha": "b4c450d7631297ce7f7b47065739d754ed00cf30"} -->
