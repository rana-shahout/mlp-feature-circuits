# Controlled feature quality

[All studies](../../README.md)

**Recursive Majority T2** · Completed 2026-12-17 UTC · Five paired replicas · Mean ± sample SD

A predicts ground truth. B reproduces frozen teacher logits. STUDENT_VAL is reused. Misaligned curves average five fixed groupings within replica. Tables retain each grouping. Oracle L1 uses nine majority gates and L2 uses twelve. Full latency includes extraction. Minima require four of five passes at a common setting. Exact oracle results require exhaustive accuracy.

TEST remains sealed for this study.

- Source run `20261217t134517z-093cf864-2054-46b6-941b-27b970c57bad` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/631d44f44128ddbba31ec49549347c159756047e) `631d44f44128ddbba31ec49549347c159756047e`
- [Configuration `majority-controls`](https://github.com/rana-shahout/mlp-feature-circuits/blob/631d44f44128ddbba31ec49549347c159756047e/configs/framework/majority-controls.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/cd9ccf5c9c454f5ffa0cdfad4a0e72f0aab7eb6d/src/framework/direction1/majority_controls/report.py)
- [Latency panel spacing revision](https://github.com/rana-shahout/mlp-feature-circuits/commit/cd9ccf5c9c454f5ffa0cdfad4a0e72f0aab7eb6d) `cd9ccf5c9c454f5ffa0cdfad4a0e72f0aab7eb6d`

### Mlp Accuracy

![Mlp Accuracy](mlp-accuracy.png)

### Mlp Agreement

![Mlp Agreement](mlp-agreement.png)

### Mlp Nmse

![Mlp Nmse](mlp-nmse.png)

### Cart Accuracy

![Cart Accuracy](cart-accuracy.png)

### Cart Agreement

![Cart Agreement](cart-agreement.png)

### Forest Accuracy

![Forest Accuracy](forest-accuracy.png)

### Forest Agreement

![Forest Agreement](forest-agreement.png)

### Cost Accuracy

![Cost Accuracy](cost-accuracy.png)

### Cost Agreement

![Cost Agreement](cost-agreement.png)

### Minimum A

![Minimum A](minimum-a.png)

### Minimum B

![Minimum B](minimum-b.png)

### Readouts A

![Readouts A](readouts-a.png)

### Readouts B

![Readouts B](readouts-b.png)

### Ceilings

![Ceilings](ceilings.png)

### Floor

![Floor](floor.png)

### Deep Accuracy

![Deep Accuracy](deep-accuracy.png)

### Deep Agreement

![Deep Agreement](deep-agreement.png)

<!-- managed-research-gallery {"date": "2026-12-17", "images": {"cart-accuracy.png": "7d07bf20cdb52be5742229ae92e6894de5b3982f25af90cf7229d5e6c603fd30", "cart-agreement.png": "f0f49e0b9b86fbed1cbe1da4d62a83d5e906583be2b4ac0100360b60215c4826", "ceilings.png": "5c012d9cd2ce8f458546edc42b4eb87ff6b894457838297fa783f5fc7734bb25", "cost-accuracy.png": "4a05c231ba617141962d29aca65bd8c5ec1744bc24685d037c7848030bc74691", "cost-agreement.png": "b40ab5b3a8bb19bbcec18d5122d5f489e1f95e582c6095a68e37bfbba99bca50", "deep-accuracy.png": "6fa6c66be446c12f0f66f30b43438ceb2c71a3f3464b2882f8d6a2cc1e56dbdb", "deep-agreement.png": "3d6bcbd0f239ed831086631d6ad02f87bfe9163533725f9f94f954394302a4f9", "floor.png": "c9cb9eea7701f844e94770e1fd9a4c4df52b058ebcaaf2ce60ff9751aa0314fb", "forest-accuracy.png": "ed77d3de1e219dda94f10bfbb0bee2ac70583e84a2e54cea90b791e61729a743", "forest-agreement.png": "0bf09dfc3aba98742dff020b454890bea968bfade8296ec8eb1ee7a94223e042", "minimum-a.png": "d3404cf5246bde02c9b2b8eedfcafce8674ec16e5cf4101fd6f2f8a4be3da282", "minimum-b.png": "43187b525a653c650b95ff3826404074e1a2939f7e40b769fd812d9530ea463c", "mlp-accuracy.png": "c9923585bf8c835a3d08f896b4f8ae023789ce1432fe4984d1fb270769aa9609", "mlp-agreement.png": "4c8488ce11216d5b1afec486c3516981eb93416346653fa084f184ee81805d22", "mlp-nmse.png": "0a397ad8d8e9823ffb2b881125901a845178eb54d3cdaa6cbce7c6af5eae249c", "readouts-a.png": "d87c90fb92df20ce1208dea4fec5712ba03bf5fd7c956aee9564601c62d51550", "readouts-b.png": "b8a9027609c0f7f39552814309c790eca9757c26b4ca5baa40609f6083e38103"}, "plot_commit": "cd9ccf5c9c454f5ffa0cdfad4a0e72f0aab7eb6d", "protocol": "majority-controls", "run": "20261217t134517z-093cf864-2054-46b6-941b-27b970c57bad", "sha": "631d44f44128ddbba31ec49549347c159756047e"} -->
