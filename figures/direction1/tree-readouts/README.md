# Tree readouts

[All studies](../../README.md)

**DNF, MNIST, absolute value and majority T2/T4** · Completed 2026-12-15 UTC · Five paired replicas · Mean ± sample SD

Which frozen features help each readout solve the task, and how closely does it reproduce the teacher?

Read **across a row** to compare features for one learner, **down a column** to compare learners on the same features, and **between panels** to compare input x with the first post-ReLU activation h1. The line separates the linear control. Use the individual site links for larger text.

Models selected by validation NMSE; TEST mean +/- sample SD across five paired replicas.

Each cell has its own selection from the tested grid. Both metrics use that same model. Sizes and runtimes can differ. TEST examples were previously evaluated, so these comparisons are exploratory. Color shows the mean within a figure and does not establish significance. Gray N/A denotes missing data.

DNF, MNIST and absolute value each share one teacher. Majority varies the teacher across five pairs at each depth. All seeds are included. Teacher validation accuracy reached 98% or higher for Majority T2 5/5, Majority T4 5/5. Dictionary seeds vary for learned features, and tree seeds are paired. Deterministic RAW ridge fits with a shared teacher can repeat exactly.

RAW uses the site directly. The sparse autoencoder (SAE) reconstructs it, and Output-aware SAE also penalizes downstream error. The transcoder (TC) predicts teacher output. JOINT reconstructs and predicts class probabilities or continuous absolute-value outputs. JOINT_logits reconstructs and predicts logits. Linear readout (ridge) fits a new affine map with bias.

[Diagnostics and efficiency][diagnostics]

[diagnostics]: #diagnostics-and-efficiency

## Task performance

TEST accuracy uses true labels. Higher is better. SD is in percentage points. For absolute value, lower function RMSE against the exact elementwise absolute value is better.

### DNF · Task accuracy (%)

[Input x](dnf-task-x.png) · [First hidden activation h1](dnf-task-h1.png)

![DNF, Task accuracy (%)](dnf-task.png)

### MNIST · Task accuracy (%)

[Input x](mnist-task-x.png) · [First hidden activation h1](mnist-task-h1.png)

![MNIST, Task accuracy (%)](mnist-task.png)

### Majority T2 · Task accuracy (%)

[Input x](recursive-majority-task-x.png) · [First hidden activation h1](recursive-majority-task-h1.png)

![Majority T2, Task accuracy (%)](recursive-majority-task.png)

### Majority T4 · Task accuracy (%)

[Input x](majority-t4-task-x.png) · [First hidden activation h1](majority-t4-task-h1.png)

![Majority T4, Task accuracy (%)](majority-t4-task.png)

### Absolute value · Function RMSE against |x|

[Input x](absolute-value-task-x.png) · [First hidden activation h1](absolute-value-task-h1.png)

![Absolute value, Function RMSE against |x|](absolute-value-task.png)

On RAW input x, random forest reached 94.33% accuracy on MNIST versus 85.80% for CART. On DNF the ordering reversed, with 80.23% versus 90.57%. For absolute value, separate trees per output had function RMSE 0.0127 versus 0.1564 for shared CART.

## Teacher-output RMSE

Lower is better. The target is the full logit vector for classification and the continuous teacher vector for absolute value. Compare within each cohort. For each replica, we take the square root of the original mean squared error over examples and coordinates, then summarize the five roots. The square-root color scale spreads small errors apart. Labels remain in raw units.

### DNF · Teacher-logit RMSE

[Input x](dnf-rmse-x.png) · [First hidden activation h1](dnf-rmse-h1.png)

![DNF, Teacher-logit RMSE](dnf-rmse.png)

### MNIST · Teacher-logit RMSE

[Input x](mnist-rmse-x.png) · [First hidden activation h1](mnist-rmse-h1.png)

![MNIST, Teacher-logit RMSE](mnist-rmse.png)

### Majority T2 · Teacher-logit RMSE

[Input x](recursive-majority-rmse-x.png) · [First hidden activation h1](recursive-majority-rmse-h1.png)

![Majority T2, Teacher-logit RMSE](recursive-majority-rmse.png)

### Majority T4 · Teacher-logit RMSE

[Input x](majority-t4-rmse-x.png) · [First hidden activation h1](majority-t4-rmse-h1.png)

![Majority T4, Teacher-logit RMSE](majority-t4-rmse.png)

### Absolute value · Teacher-output RMSE

[Input x](absolute-value-rmse-x.png) · [First hidden activation h1](absolute-value-rmse-h1.png)

![Absolute value, Teacher-output RMSE](absolute-value-rmse.png)

## Diagnostics and efficiency

A positive gap means higher NMSE on validation than FIT. Ridge uses zero nodes. Storage and latency use logarithmic color scales where marked. Latency is measured on the same CPU within a comparison. Hardware can differ across cells.

| Cohort | Gap | Readout | Trees | End to end |
|---|---|---|---|---|
| DNF | [Validation − FIT NMSE](dnf-gap.png) | [Readout storage (KiB)](dnf-bytes.png) | [Total tree nodes](dnf-nodes.png) | [Complete CPU latency (µs per batch of 256)](dnf-latency.png) |
| MNIST | [Validation − FIT NMSE](mnist-gap.png) | [Readout storage (KiB)](mnist-bytes.png) | [Total tree nodes](mnist-nodes.png) | [Complete CPU latency (µs per batch of 256)](mnist-latency.png) |
| Majority T2 | [Validation − FIT NMSE](recursive-majority-gap.png) | [Readout storage (KiB)](recursive-majority-bytes.png) | [Total tree nodes](recursive-majority-nodes.png) | [Complete CPU latency (µs per batch of 256)](recursive-majority-latency.png) |
| Majority T4 | [Validation − FIT NMSE](majority-t4-gap.png) | [Readout storage (KiB)](majority-t4-bytes.png) | [Total tree nodes](majority-t4-nodes.png) | [Complete CPU latency (µs per batch of 256)](majority-t4-latency.png) |
| Absolute value | [Validation − FIT NMSE](absolute-value-gap.png) | [Readout storage (KiB)](absolute-value-bytes.png) | [Total tree nodes](absolute-value-nodes.png) | [Complete CPU latency (µs per batch of 256)](absolute-value-latency.png) |

### Selected configurations and costs

Each row uses one validation choice across all splits. The configuration key below specifies the grid options. Node counts include every tree. Readout bytes count inference arrays. Total bytes include the frozen encoder and any retained prefix. Latencies include those stages on one CPU thread, in microseconds per batch. A missing timing leaves the performance record intact.

| Key | Readout | Options |
|---|---|---|
| G01 | Extra Trees | `{'max_leaf_nodes': 4096, 'n_estimators': 16, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'bootstrap': False}` |
| G02 | Linear readout (ridge) | `{'alpha': 1.0, 'solver': 'cholesky', 'fit_intercept': True}` |
| G03 | Extra Trees | `{'max_leaf_nodes': 512, 'n_estimators': 12, 'max_features': 0.1, 'min_samples_leaf': 4, 'bootstrap': False}` |
| G04 | CART | `{'max_leaf_nodes': 128, 'min_samples_leaf': 4}` |
| G05 | Random forest | `{'max_leaf_nodes': 512, 'n_estimators': 12, 'max_features': 0.1, 'min_samples_leaf': 4, 'bootstrap': True}` |
| G06 | CART | `{'max_leaf_nodes': None, 'min_samples_leaf': 1}` |
| G07 | CART | `{'max_leaf_nodes': 1024, 'min_samples_leaf': 16, 'ccp_alpha': 1e-05}` |
| G08 | Random forest | `{'max_leaf_nodes': 4096, 'n_estimators': 16, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'bootstrap': True}` |
| G09 | Separate tree per output | `{'total_leaves': 16384, 'min_samples_leaf': 1, 'max_features': 'sqrt'}` |
| G10 | Linear readout (ridge) | `{'alpha': 100.0, 'solver': 'cholesky', 'fit_intercept': True}` |
| G11 | Separate tree per output | `{'total_leaves': 1024, 'min_samples_leaf': 16, 'max_features': 1.0}` |

<details><summary>DNF · Input x · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G07 | 0.2644 ± 0 | 0.2809 ± 0 | 2047 ± 0 | 1.638e+05 ± 0 | 1.638e+05 ± 0 | 106.6 ± 3.7 | 116.4 ± 3.96 |
| CART | SAE | G04 | 0.8301 ± 0.0158 | 0.8724 ± 0.0207 | 255 ± 0 | 2.04e+04 ± 0 | 1.538e+05 ± 0 | 166.7 ± 2.9 | 677.7 ± 31.5 |
| CART | TC | G06 | 0 ± 0 | 0.02634 ± 0.00398 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.613e+07 ± 0 | 164.2 ± 5.18 | 689.3 ± 27.1 |
| CART | Output-aware SAE | G07 | 0.4307 ± 0.0439 | 0.5627 ± 0.0542 | 2047 ± 0 | 1.638e+05 ± 0 | 2.971e+05 ± 0 | 171.1 ± 4.71 | 581.5 ± 26.6 |
| CART | JOINT | G07 | 0.2192 ± 0.00893 | 0.2957 ± 0.0131 | 2047 ± 0 | 1.638e+05 ± 0 | 2.971e+05 ± 0 | 159.6 ± 4.16 | 617.8 ± 12.9 |
| CART | JOINT_logits | G06 | 0 ± 0 | 0.01573 ± 0.000594 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.613e+07 ± 0 | 174.2 ± 2.9 | 695.3 ± 15 |
| Random forest | RAW | G08 | 0.315 ± 0.004 | 0.4255 ± 0.00547 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.048e+07 ± 0 | 1145 ± 35.3 | 1725 ± 50.6 |
| Random forest | SAE | G08 | 0.4573 ± 0.00584 | 0.766 ± 0.0125 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.062e+07 ± 0 | 1272 ± 51.4 | 3530 ± 622 |
| Random forest | TC | G08 | 0.01224 ± 0.00345 | 0.02839 ± 0.00808 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.062e+07 ± 0 | 1158 ± 53.2 | 2913 ± 669 |
| Random forest | Output-aware SAE | G05 | 0.4706 ± 0.0359 | 0.5191 ± 0.04 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.115e+06 ± 0 | 987.6 ± 36.1 | 1915 ± 155 |
| Random forest | JOINT | G05 | 0.323 ± 0.0155 | 0.3531 ± 0.0172 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.115e+06 ± 0 | 925 ± 57.8 | 1736 ± 19.1 |
| Random forest | JOINT_logits | G05 | 0.01577 ± 0.000803 | 0.01893 ± 0.000843 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.115e+06 ± 0 | 1087 ± 57.8 | 1939 ± 71 |
| Extra Trees | RAW | G01 | 0.3017 ± 0.0036 | 0.4132 ± 0.00509 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.048e+07 ± 0 | 1108 ± 16.7 | 1925 ± 241 |
| Extra Trees | SAE | G03 | 0.7779 ± 0.0112 | 0.8186 ± 0.0135 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.115e+06 ± 0 | 1025 ± 33.3 | 1962 ± 37.8 |
| Extra Trees | TC | G01 | 0.0182 ± 0.00571 | 0.0347 ± 0.00977 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.062e+07 ± 0 | 1181 ± 56 | 2544 ± 255 |
| Extra Trees | Output-aware SAE | G03 | 0.5717 ± 0.0237 | 0.5933 ± 0.0249 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.115e+06 ± 0 | 996.7 ± 15.3 | 1827 ± 56.1 |
| Extra Trees | JOINT | G01 | 0.283 ± 0.00835 | 0.3972 ± 0.0111 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.062e+07 ± 0 | 1138 ± 53.5 | 2430 ± 100 |
| Extra Trees | JOINT_logits | G03 | 0.01921 ± 0.00144 | 0.02139 ± 0.00145 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.115e+06 ± 0 | 1061 ± 17.6 | 1926 ± 82.9 |
| Separate tree per output | RAW | G11 | 0.3163 ± 0 | 0.3235 ± 0 | 2046 ± 0 | 1.473e+05 ± 0 | 1.473e+05 ± 0 | 204.8 ± 12.1 | 224.9 ± 10.1 |
| Separate tree per output | SAE | G11 | 0.748 ± 0.0139 | 0.8797 ± 0.0227 | 2046 ± 0 | 1.473e+05 ± 0 | 2.807e+05 ± 0 | 268.6 ± 9.36 | 857.9 ± 17.1 |
| Separate tree per output | TC | G11 | 0.02212 ± 0.00471 | 0.03138 ± 0.00571 | 2046 ± 0 | 1.473e+05 ± 0 | 2.807e+05 ± 0 | 263.1 ± 16.4 | 817.4 ± 50 |
| Separate tree per output | Output-aware SAE | G11 | 0.4829 ± 0.0491 | 0.5593 ± 0.0566 | 2046 ± 0 | 1.473e+05 ± 0 | 2.807e+05 ± 0 | 279.8 ± 14.9 | 750.8 ± 15.3 |
| Separate tree per output | JOINT | G11 | 0.2578 ± 0.0128 | 0.2897 ± 0.0161 | 2046 ± 0 | 1.473e+05 ± 0 | 2.807e+05 ± 0 | 259.3 ± 16.2 | 772.3 ± 24.4 |
| Separate tree per output | JOINT_logits | G11 | 0.01561 ± 0.000208 | 0.02123 ± 0.000563 | 2046 ± 0 | 1.473e+05 ± 0 | 2.807e+05 ± 0 | 275.4 ± 5.99 | 803.8 ± 20.7 |
| Linear readout (ridge) | RAW | G02 | 0.5734 ± 0 | 0.5687 ± 0 | 0 ± 0 | 1040 ± 0 | 1040 ± 0 | 101.5 ± 6.31 | 118.8 ± 2.53 |
| Linear readout (ridge) | SAE | G02 | 0.5615 ± 0.00221 | 0.5577 ± 0.000716 | 0 ± 0 | 8208 ± 0 | 1.416e+05 ± 0 | 162.2 ± 4.22 | 770.3 ± 30.1 |
| Linear readout (ridge) | TC | G02 | 0.005925 ± 0.000349 | 0.006604 ± 0.00034 | 0 ± 0 | 8208 ± 0 | 1.416e+05 ± 0 | 158.7 ± 6.35 | 750.8 ± 30.4 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.5033 ± 0.0161 | 0.4969 ± 0.0183 | 0 ± 0 | 8208 ± 0 | 1.416e+05 ± 0 | 163.7 ± 7.81 | 674.7 ± 29.4 |
| Linear readout (ridge) | JOINT | G02 | 0.2412 ± 0.00716 | 0.2456 ± 0.00796 | 0 ± 0 | 8208 ± 0 | 1.416e+05 ± 0 | 155.5 ± 7.34 | 700.2 ± 25.4 |
| Linear readout (ridge) | JOINT_logits | G02 | 0.003183 ± 0.00015 | 0.003417 ± 0.000147 | 0 ± 0 | 8208 ± 0 | 1.416e+05 ± 0 | 166.7 ± 2.92 | 760.3 ± 14.2 |

</details>

<details><summary>DNF · First hidden activation h1 · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G06 | 0 ± 0 | 0.01839 ± 0.000447 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.607e+07 ± 0 | 146.7 ± 5.26 | 307.3 ± 13.6 |
| CART | SAE | G06 | 0 ± 0 | 0.02131 ± 0.00192 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.659e+07 ± 0 | 192.8 ± 6.61 | 1410 ± 29.7 |
| CART | TC | G07 | 0.009594 ± 0.00222 | 0.01452 ± 0.00367 | 2047 ± 0 | 1.638e+05 ± 0 | 7.577e+05 ± 0 | 195.3 ± 11.3 | 1250 ± 68.9 |
| CART | Output-aware SAE | G06 | 0 ± 0 | 0.01826 ± 0.00162 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.659e+07 ± 0 | 197.5 ± 5.63 | 1419 ± 36.8 |
| CART | JOINT | G06 | 0 ± 0 | 0.03032 ± 0.0115 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.659e+07 ± 0 | 195.6 ± 6.57 | 1380 ± 62.5 |
| CART | JOINT_logits | G06 | 0 ± 0 | 0.04104 ± 0.0144 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.659e+07 ± 0 | 196.8 ± 7.5 | 1355 ± 24.8 |
| Random forest | RAW | G08 | 0.006958 ± 0.000284 | 0.01767 ± 0.000846 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.055e+07 ± 0 | 1169 ± 56.3 | 2421 ± 527 |
| Random forest | SAE | G08 | 0.009046 ± 0.000972 | 0.01939 ± 0.00231 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.108e+07 ± 0 | 1209 ± 38.6 | 3802 ± 540 |
| Random forest | TC | G08 | 0.006156 ± 0.000684 | 0.009922 ± 0.00135 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.108e+07 ± 0 | 1231 ± 37.5 | 4350 ± 811 |
| Random forest | Output-aware SAE | G08 | 0.007017 ± 0.0003 | 0.015 ± 0.000516 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.108e+07 ± 0 | 1271 ± 65.1 | 4564 ± 324 |
| Random forest | JOINT | G05 | 0.029 ± 0.00657 | 0.03431 ± 0.0075 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.576e+06 ± 0 | 1020 ± 31.5 | 2641 ± 74.9 |
| Random forest | JOINT_logits | G08 | 0.02413 ± 0.00445 | 0.04726 ± 0.00756 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.108e+07 ± 0 | 1256 ± 42.7 | 4494 ± 341 |
| Extra Trees | RAW | G01 | 0.008336 ± 0.000182 | 0.01749 ± 0.000486 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.055e+07 ± 0 | 1185 ± 63.4 | 2077 ± 214 |
| Extra Trees | SAE | G01 | 0.01496 ± 0.00193 | 0.02506 ± 0.00265 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.108e+07 ± 0 | 1248 ± 15.8 | 3623 ± 385 |
| Extra Trees | TC | G01 | 0.007284 ± 0.00101 | 0.01122 ± 0.00218 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.108e+07 ± 0 | 1266 ± 44.6 | 3959 ± 343 |
| Extra Trees | Output-aware SAE | G01 | 0.009999 ± 0.000782 | 0.01749 ± 0.00124 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.108e+07 ± 0 | 1322 ± 42.5 | 4046 ± 407 |
| Extra Trees | JOINT | G03 | 0.04325 ± 0.00914 | 0.04696 ± 0.00939 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.576e+06 ± 0 | 1020 ± 37.1 | 2677 ± 223 |
| Extra Trees | JOINT_logits | G01 | 0.03885 ± 0.00704 | 0.05694 ± 0.00925 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.108e+07 ± 0 | 1266 ± 10.9 | 3950 ± 416 |
| Separate tree per output | RAW | G11 | 0.01672 ± 0 | 0.02357 ± 2.24e-05 | 2046 ± 0 | 1.473e+05 ± 0 | 2.139e+05 ± 0 | 248.2 ± 14 | 407.4 ± 14.4 |
| Separate tree per output | SAE | G11 | 0.01722 ± 0.00213 | 0.02412 ± 0.00299 | 2046 ± 0 | 1.473e+05 ± 0 | 7.412e+05 ± 0 | 302.3 ± 7.72 | 1521 ± 47.9 |
| Separate tree per output | TC | G11 | 0.01126 ± 0.00262 | 0.01574 ± 0.00424 | 2046 ± 0 | 1.473e+05 ± 0 | 7.412e+05 ± 0 | 302.1 ± 10.8 | 1387 ± 47.2 |
| Separate tree per output | Output-aware SAE | G11 | 0.01396 ± 0.00161 | 0.01953 ± 0.00235 | 2046 ± 0 | 1.473e+05 ± 0 | 7.412e+05 ± 0 | 312.3 ± 6.64 | 1501 ± 43.7 |
| Separate tree per output | JOINT | G11 | 0.02483 ± 0.00956 | 0.03377 ± 0.0119 | 2046 ± 0 | 1.473e+05 ± 0 | 7.412e+05 ± 0 | 301.3 ± 6.03 | 1466 ± 72.7 |
| Separate tree per output | JOINT_logits | G11 | 0.03612 ± 0.0134 | 0.04819 ± 0.0167 | 2046 ± 0 | 1.473e+05 ± 0 | 7.412e+05 ± 0 | 301.1 ± 9.94 | 1486 ± 62.6 |
| Linear readout (ridge) | RAW | G02 | 2.087e-08 ± 0 | 2.13e-08 ± 0 | 0 ± 0 | 4112 ± 0 | 7.067e+04 ± 0 | 137.1 ± 5.87 | 317.1 ± 13.6 |
| Linear readout (ridge) | SAE | G02 | 0.0015 ± 8.54e-05 | 0.001509 ± 8.23e-05 | 0 ± 0 | 8208 ± 0 | 6.021e+05 ± 0 | 194.6 ± 3.51 | 1457 ± 42.9 |
| Linear readout (ridge) | TC | G02 | 0.002728 ± 0.000472 | 0.002927 ± 0.000518 | 0 ± 0 | 8208 ± 0 | 6.021e+05 ± 0 | 189.5 ± 7.49 | 1426 ± 121 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.0006264 ± 3.47e-05 | 0.0006624 ± 4.14e-05 | 0 ± 0 | 8208 ± 0 | 6.021e+05 ± 0 | 198.8 ± 6.06 | 1453 ± 41.5 |
| Linear readout (ridge) | JOINT | G02 | 0.002405 ± 0.000346 | 0.002438 ± 0.000348 | 0 ± 0 | 8208 ± 0 | 6.021e+05 ± 0 | 193.1 ± 8.54 | 1402 ± 16 |
| Linear readout (ridge) | JOINT_logits | G02 | 0.0004326 ± 2.83e-05 | 0.0004792 ± 2.93e-05 | 0 ± 0 | 8208 ± 0 | 6.021e+05 ± 0 | 193.9 ± 4.52 | 1426 ± 57 |

</details>

<details><summary>MNIST · Input x · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G07 | 0.1958 ± 0 | 0.243 ± 6.92e-05 | 2047 ± 0 | 2.948e+05 ± 0 | 2.948e+05 ± 0 | 107.4 ± 5.64 | 158.2 ± 10.5 |
| CART | SAE | G07 | 0.2358 ± 0.00555 | 0.2946 ± 0.00647 | 2047 ± 0 | 2.948e+05 ± 0 | 3.513e+06 ± 0 | 248.7 ± 16.8 | 5214 ± 355 |
| CART | TC | G07 | 0.1392 ± 0.00219 | 0.1657 ± 0.0019 | 2047 ± 0 | 2.948e+05 ± 0 | 3.513e+06 ± 0 | 233.5 ± 4.45 | 5319 ± 398 |
| CART | Output-aware SAE | G07 | 0.2203 ± 0.00268 | 0.2746 ± 0.00555 | 2047 ± 0 | 2.948e+05 ± 0 | 3.513e+06 ± 0 | 243.7 ± 10.8 | 5162 ± 448 |
| CART | JOINT | G07 | 0.1809 ± 0.00371 | 0.2269 ± 0.00552 | 2047 ± 0 | 2.948e+05 ± 0 | 3.513e+06 ± 0 | 231.4 ± 4.47 | 5432 ± 858 |
| CART | JOINT_logits | G07 | 0.1593 ± 0.00477 | 0.1921 ± 0.00581 | 2047 ± 0 | 2.948e+05 ± 0 | 3.513e+06 ± 0 | 234.6 ± 8.62 | 4977 ± 414 |
| Random forest | RAW | G08 | 0.07803 ± 0.000278 | 0.1265 ± 0.000676 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 1.887e+07 ± 0 | 1124 ± 55.1 | 2523 ± 432 |
| Random forest | SAE | G08 | 0.1234 ± 0.00197 | 0.2021 ± 0.00353 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1508 ± 145 | 9014 ± 1.11e+03 |
| Random forest | TC | G08 | 0.07369 ± 0.0012 | 0.1094 ± 0.00166 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1322 ± 70.4 | 8513 ± 895 |
| Random forest | Output-aware SAE | G08 | 0.1163 ± 0.00279 | 0.1899 ± 0.00454 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1341 ± 86.5 | 8292 ± 1.27e+03 |
| Random forest | JOINT | G08 | 0.1088 ± 0.00156 | 0.1749 ± 0.00311 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1317 ± 51.5 | 7326 ± 556 |
| Random forest | JOINT_logits | G08 | 0.07853 ± 0.0016 | 0.1223 ± 0.00264 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1490 ± 228 | 9369 ± 1.87e+03 |
| Extra Trees | RAW | G01 | 0.08548 ± 0.000514 | 0.1336 ± 0.000783 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 1.887e+07 ± 0 | 1135 ± 54.4 | 2416 ± 783 |
| Extra Trees | SAE | G01 | 0.1685 ± 0.00404 | 0.2422 ± 0.00585 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1502 ± 123 | 8747 ± 1.35e+03 |
| Extra Trees | TC | G01 | 0.08562 ± 0.00239 | 0.1179 ± 0.00252 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1337 ± 78.6 | 8546 ± 1.02e+03 |
| Extra Trees | Output-aware SAE | G01 | 0.1583 ± 0.00494 | 0.2282 ± 0.00637 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1332 ± 64.3 | 8410 ± 1.19e+03 |
| Extra Trees | JOINT | G01 | 0.137 ± 0.00213 | 0.1983 ± 0.00297 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1767 ± 619 | 7498 ± 614 |
| Extra Trees | JOINT_logits | G01 | 0.09367 ± 0.00185 | 0.1336 ± 0.00279 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.209e+07 ± 0 | 1552 ± 591 | 9811 ± 1.08e+03 |
| Separate tree per output | RAW | G09 | 0.1187 ± 0.0014 | 0.227 ± 0.003 | 3.276e+04 ± 0 | 2.359e+06 ± 0 | 2.359e+06 ± 0 | 901.9 ± 36.9 | 1655 ± 69 |
| Separate tree per output | SAE | G11 | 0.2635 ± 0.00168 | 0.2858 ± 0.00416 | 2038 ± 0 | 1.467e+05 ± 0 | 3.365e+06 ± 0 | 1100 ± 58.5 | 6908 ± 698 |
| Separate tree per output | TC | G11 | 0.1384 ± 0.00172 | 0.1494 ± 0.00202 | 2038 ± 0 | 1.467e+05 ± 0 | 3.365e+06 ± 0 | 1080 ± 47.3 | 6987 ± 509 |
| Separate tree per output | Output-aware SAE | G11 | 0.2437 ± 0.0043 | 0.2641 ± 0.00396 | 2038 ± 0 | 1.467e+05 ± 0 | 3.365e+06 ± 0 | 1083 ± 28.7 | 6766 ± 713 |
| Separate tree per output | JOINT | G11 | 0.1948 ± 0.00298 | 0.2158 ± 0.00519 | 2038 ± 0 | 1.467e+05 ± 0 | 3.365e+06 ± 0 | 1101 ± 39 | 6686 ± 1.1e+03 |
| Separate tree per output | JOINT_logits | G11 | 0.1679 ± 0.00408 | 0.1833 ± 0.00472 | 2038 ± 0 | 1.467e+05 ± 0 | 3.365e+06 ± 0 | 1344 ± 388 | 7283 ± 1.46e+03 |
| Linear readout (ridge) | RAW | G02 | 0.1444 ± 0 | 0.146 ± 0 | 0 ± 0 | 6.28e+04 ± 0 | 6.28e+04 ± 0 | 104.4 ± 6.54 | 368.7 ± 18 |
| Linear readout (ridge) | SAE | G02 | 0.1527 ± 0.000561 | 0.1509 ± 0.000342 | 0 ± 0 | 8.2e+04 ± 0 | 3.3e+06 ± 0 | 245.4 ± 10.6 | 5848 ± 568 |
| Linear readout (ridge) | TC | G02 | 0.005985 ± 0.000396 | 0.008231 ± 0.000409 | 0 ± 0 | 8.2e+04 ± 0 | 3.3e+06 ± 0 | 240 ± 4.29 | 5750 ± 472 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.1431 ± 0.00181 | 0.1413 ± 0.00153 | 0 ± 0 | 8.2e+04 ± 0 | 3.3e+06 ± 0 | 240.8 ± 10.5 | 5734 ± 582 |
| Linear readout (ridge) | JOINT | G02 | 0.07772 ± 0.000357 | 0.08349 ± 0.000499 | 0 ± 0 | 8.2e+04 ± 0 | 3.3e+06 ± 0 | 236.6 ± 1.29 | 5436 ± 559 |
| Linear readout (ridge) | JOINT_logits | G02 | 0.02023 ± 0.00031 | 0.0227 ± 0.000303 | 0 ± 0 | 8.2e+04 ± 0 | 3.3e+06 ± 0 | 232.9 ± 10.1 | 5814 ± 740 |

</details>

<details><summary>MNIST · First hidden activation h1 · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G07 | 0.1461 ± 0 | 0.1787 ± 2.75e-05 | 2047 ± 0 | 2.948e+05 ± 0 | 1.099e+06 ± 0 | 154.9 ± 6.22 | 1374 ± 270 |
| CART | SAE | G07 | 0.1621 ± 0.00514 | 0.1973 ± 0.00815 | 2047 ± 0 | 2.948e+05 ± 0 | 2.152e+06 ± 0 | 229.4 ± 9.34 | 3263 ± 305 |
| CART | TC | G07 | 0.1431 ± 0.0103 | 0.171 ± 0.0125 | 2047 ± 0 | 2.948e+05 ± 0 | 2.152e+06 ± 0 | 232 ± 21.1 | 4864 ± 1.86e+03 |
| CART | Output-aware SAE | G07 | 0.1489 ± 0.00152 | 0.1809 ± 0.00393 | 2047 ± 0 | 2.948e+05 ± 0 | 2.152e+06 ± 0 | 213.3 ± 3.34 | 3283 ± 559 |
| CART | JOINT | G07 | 0.1275 ± 0.00124 | 0.1523 ± 0.00313 | 2047 ± 0 | 2.948e+05 ± 0 | 2.152e+06 ± 0 | 217.7 ± 1.87 | 3352 ± 568 |
| CART | JOINT_logits | G07 | 0.1296 ± 0.00202 | 0.1555 ± 0.00295 | 2047 ± 0 | 2.948e+05 ± 0 | 2.152e+06 ± 0 | 217.3 ± 2.56 | 3201 ± 237 |
| Random forest | RAW | G08 | 0.05376 ± 7.33e-05 | 0.08597 ± 0.000423 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 1.968e+07 ± 0 | 1319 ± 210 | 4197 ± 1.76e+03 |
| Random forest | SAE | G08 | 0.0781 ± 0.000952 | 0.1251 ± 0.00183 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1627 ± 430 | 6881 ± 1.51e+03 |
| Random forest | TC | G08 | 0.07532 ± 0.00435 | 0.1191 ± 0.00989 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 2156 ± 548 | 9463 ± 2.77e+03 |
| Random forest | Output-aware SAE | G08 | 0.07115 ± 0.000602 | 0.1114 ± 0.00201 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1209 ± 51.7 | 6668 ± 1.11e+03 |
| Random forest | JOINT | G08 | 0.07871 ± 0.000847 | 0.1191 ± 0.00102 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1206 ± 16.2 | 5881 ± 1.03e+03 |
| Random forest | JOINT_logits | G08 | 0.0604 ± 0.000854 | 0.09303 ± 0.00154 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1278 ± 59.7 | 8827 ± 1.86e+03 |
| Extra Trees | RAW | G01 | 0.06131 ± 0.000233 | 0.09207 ± 0.000731 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 1.968e+07 ± 0 | 1166 ± 46.2 | 5010 ± 1.79e+03 |
| Extra Trees | SAE | G01 | 0.1077 ± 0.00288 | 0.1532 ± 0.00304 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1601 ± 372 | 6824 ± 1.89e+03 |
| Extra Trees | TC | G01 | 0.09921 ± 0.00927 | 0.1351 ± 0.0125 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1955 ± 921 | 1.142e+04 ± 2.56e+03 |
| Extra Trees | Output-aware SAE | G01 | 0.0951 ± 0.00307 | 0.1347 ± 0.00395 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1209 ± 25.9 | 5875 ± 1.24e+03 |
| Extra Trees | JOINT | G01 | 0.1028 ± 0.00281 | 0.1388 ± 0.00338 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1192 ± 11.2 | 5919 ± 1.45e+03 |
| Extra Trees | JOINT_logits | G01 | 0.07871 ± 0.00117 | 0.1107 ± 0.00154 | 1.311e+05 ± 0 | 1.887e+07 ± 0 | 2.073e+07 ± 0 | 1370 ± 183 | 6378 ± 913 |
| Separate tree per output | RAW | G09 | 0.07102 ± 0.000764 | 0.1442 ± 0.00275 | 3.276e+04 ± 0 | 2.359e+06 ± 0 | 3.162e+06 ± 0 | 980.5 ± 92.7 | 3528 ± 1.01e+03 |
| Separate tree per output | SAE | G11 | 0.1656 ± 0.00518 | 0.1807 ± 0.00582 | 2038 ± 0 | 1.467e+05 ± 0 | 2.004e+06 ± 0 | 1141 ± 118 | 4516 ± 138 |
| Separate tree per output | TC | G11 | 0.1561 ± 0.0186 | 0.1686 ± 0.021 | 2038 ± 0 | 1.467e+05 ± 0 | 2.004e+06 ± 0 | 1320 ± 438 | 6637 ± 2.09e+03 |
| Separate tree per output | Output-aware SAE | G11 | 0.1467 ± 0.00133 | 0.1604 ± 0.00226 | 2038 ± 0 | 1.467e+05 ± 0 | 2.004e+06 ± 0 | 1018 ± 11.4 | 5422 ± 1.03e+03 |
| Separate tree per output | JOINT | G11 | 0.1288 ± 0.00173 | 0.1385 ± 0.00187 | 2038 ± 0 | 1.467e+05 ± 0 | 2.004e+06 ± 0 | 1049 ± 73.2 | 4386 ± 133 |
| Separate tree per output | JOINT_logits | G11 | 0.1245 ± 0.00209 | 0.1368 ± 0.00324 | 2038 ± 0 | 1.467e+05 ± 0 | 2.004e+06 ± 0 | 1043 ± 7.56 | 4832 ± 398 |
| Linear readout (ridge) | RAW | G02 | 3.256e-10 ± 3.55e-21 | 3.158e-10 ± 5.03e-21 | 0 ± 0 | 2.056e+04 ± 0 | 8.244e+05 ± 0 | 150.8 ± 4.4 | 1415 ± 231 |
| Linear readout (ridge) | SAE | G02 | 0.005043 ± 0.00023 | 0.005129 ± 0.000238 | 0 ± 0 | 8.2e+04 ± 0 | 1.94e+06 ± 0 | 233 ± 9.7 | 4468 ± 922 |
| Linear readout (ridge) | TC | G02 | 0.008698 ± 0.00521 | 0.008667 ± 0.00519 | 0 ± 0 | 8.2e+04 ± 0 | 1.94e+06 ± 0 | N/A | 5917 ± 918 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.003482 ± 0.000167 | 0.003552 ± 0.000187 | 0 ± 0 | 8.2e+04 ± 0 | 1.94e+06 ± 0 | 212.5 ± 4.35 | 3633 ± 731 |
| Linear readout (ridge) | JOINT | G02 | 0.01078 ± 0.00265 | 0.01086 ± 0.00266 | 0 ± 0 | 8.2e+04 ± 0 | 1.94e+06 ± 0 | 220.1 ± 3.35 | 4055 ± 870 |
| Linear readout (ridge) | JOINT_logits | G02 | 0.001112 ± 5.92e-05 | 0.001128 ± 6.51e-05 | 0 ± 0 | 8.2e+04 ± 0 | 1.94e+06 ± 0 | 221.3 ± 3.16 | 3428 ± 455 |

</details>

<details><summary>Majority T2 · Input x · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G07 | 0.5171 ± 0.00253 | 0.5913 ± 0.00586 | 2047 ± 0 | 1.638e+05 ± 0 | 1.638e+05 ± 0 | 103.4 ± 0.696 | 113.7 ± 2.92 |
| CART | SAE | G07 | 0.4301 ± 0.0219 | 0.547 ± 0.0265 | 2047 ± 0 | 1.638e+05 ± 0 | 2.212e+05 ± 0 | 162 ± 9.36 | 564.1 ± 21.2 |
| CART | TC | G06 | 0 ± 0 | 0.1748 ± 0.0399 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.606e+07 ± 0 | 156 ± 7.55 | 578.9 ± 15.4 |
| CART | Output-aware SAE | G07 | 0.3774 ± 0.0195 | 0.4819 ± 0.0248 | 2047 ± 0 | 1.638e+05 ± 0 | 2.212e+05 ± 0 | 172.8 ± 13 | 518.2 ± 18.3 |
| CART | JOINT | G07 | 0.1499 ± 0.0166 | 0.1886 ± 0.0208 | 2047 ± 0 | 1.638e+05 ± 0 | 2.212e+05 ± 0 | 155.4 ± 6.68 | 552.4 ± 23.2 |
| CART | JOINT_logits | G06 | 0 ± 0 | 0.192 ± 0.0794 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.606e+07 ± 0 | 153 ± 1.38 | 595.3 ± 43.8 |
| Random forest | RAW | G08 | 0.3118 ± 0.00167 | 0.4016 ± 0.00299 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.048e+07 ± 0 | 1074 ± 8.09 | 1677 ± 49.5 |
| Random forest | SAE | G08 | 0.249 ± 0.00454 | 0.405 ± 0.00701 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1173 ± 44.6 | 2438 ± 154 |
| Random forest | TC | G08 | 0.04743 ± 0.00333 | 0.08294 ± 0.00587 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1185 ± 79.8 | 2386 ± 185 |
| Random forest | Output-aware SAE | G08 | 0.2377 ± 0.00564 | 0.383 ± 0.00868 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1135 ± 37.8 | 2425 ± 132 |
| Random forest | JOINT | G08 | 0.07228 ± 0.0034 | 0.1247 ± 0.00537 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1091 ± 31.4 | 2310 ± 112 |
| Random forest | JOINT_logits | G08 | 0.05537 ± 0.0154 | 0.09503 ± 0.0252 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1128 ± 12.5 | 2384 ± 160 |
| Extra Trees | RAW | G01 | 0.2937 ± 0.00156 | 0.3933 ± 0.00361 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.048e+07 ± 0 | 1084 ± 9.75 | 1671 ± 9.86 |
| Extra Trees | SAE | G01 | 0.3314 ± 0.00862 | 0.4429 ± 0.0125 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1185 ± 59.3 | 2559 ± 240 |
| Extra Trees | TC | G01 | 0.09518 ± 0.00474 | 0.1331 ± 0.00594 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1181 ± 48.4 | 2324 ± 80.5 |
| Extra Trees | Output-aware SAE | G01 | 0.3277 ± 0.0118 | 0.4256 ± 0.0179 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1196 ± 41.8 | 2416 ± 128 |
| Extra Trees | JOINT | G01 | 0.1208 ± 0.0018 | 0.1667 ± 0.00289 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1111 ± 24.8 | 2271 ± 60.6 |
| Extra Trees | JOINT_logits | G01 | 0.1088 ± 0.0148 | 0.1516 ± 0.0191 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1139 ± 12.8 | 2286 ± 66.8 |
| Separate tree per output | RAW | G11 | 0.5832 ± 0.00921 | 0.6304 ± 0.00718 | 2046 ± 0 | 1.473e+05 ± 0 | 1.473e+05 ± 0 | 197.9 ± 1.38 | 214.1 ± 1.03 |
| Separate tree per output | SAE | G11 | 0.4946 ± 0.0243 | 0.5654 ± 0.0278 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 265.5 ± 11.7 | 717.1 ± 30.5 |
| Separate tree per output | TC | G11 | 0.2004 ± 0.0419 | 0.2233 ± 0.0467 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 254.8 ± 9.89 | 710.3 ± 35.3 |
| Separate tree per output | Output-aware SAE | G11 | 0.4263 ± 0.0248 | 0.4885 ± 0.0279 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 272.8 ± 18.8 | 689.4 ± 31 |
| Separate tree per output | JOINT | G11 | 0.1905 ± 0.0172 | 0.2134 ± 0.0203 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 251 ± 20.5 | 714.1 ± 32.7 |
| Separate tree per output | JOINT_logits | G11 | 0.2055 ± 0.0613 | 0.2329 ± 0.0654 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 247.5 ± 1.74 | 684.7 ± 6.78 |
| Linear readout (ridge) | RAW | G02 | 0.3345 ± 0.0034 | 0.3306 ± 0.00318 | 0 ± 0 | 448 ± 0 | 448 ± 0 | 97.62 ± 1.12 | 108.2 ± 0.51 |
| Linear readout (ridge) | SAE | G02 | 0.3339 ± 0.00347 | 0.3303 ± 0.00332 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 163.4 ± 10.7 | 706 ± 72.4 |
| Linear readout (ridge) | TC | G02 | 0.0005796 ± 1.68e-05 | 0.0006406 ± 2.25e-05 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 152.9 ± 10.2 | 633.5 ± 22.7 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.3333 ± 0.0036 | 0.3296 ± 0.00313 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 151.7 ± 3.92 | 629.1 ± 32.2 |
| Linear readout (ridge) | JOINT | G02 | 0.03307 ± 0.000856 | 0.03303 ± 0.00114 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 152.7 ± 10.6 | 641.3 ± 46.5 |
| Linear readout (ridge) | JOINT_logits | G02 | 0.002447 ± 0.000299 | 0.002566 ± 0.000323 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 148.3 ± 0.798 | 625.5 ± 23 |

</details>

<details><summary>Majority T2 · First hidden activation h1 · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G07 | 0.1593 ± 0.0308 | 0.1998 ± 0.0375 | 2047 ± 0 | 1.638e+05 ± 0 | 1.924e+05 ± 0 | 135.5 ± 1.61 | 208.5 ± 3.43 |
| CART | SAE | G07 | 0.1714 ± 0.00932 | 0.2208 ± 0.0111 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 177.5 ± 1.11 | 1141 ± 5.37 |
| CART | TC | G06 | 0 ± 0 | 0.01829 ± 0.0111 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.656e+07 ± 0 | 177.8 ± 0.356 | 1119 ± 32.5 |
| CART | Output-aware SAE | G07 | 0.005017 ± 0.00107 | 0.006705 ± 0.00154 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 179.5 ± 0.799 | 1153 ± 6.99 |
| CART | JOINT | G07 | 0.00257 ± 0.000604 | 0.003288 ± 0.000772 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 187.8 ± 1.95 | 1235 ± 15.9 |
| CART | JOINT_logits | G07 | 0.08503 ± 0.00861 | 0.1156 ± 0.0116 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 192.7 ± 4.55 | 1185 ± 21.5 |
| Random forest | RAW | G08 | 0.0845 ± 0.00806 | 0.155 ± 0.0126 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.051e+07 ± 0 | 1095 ± 16.9 | 1874 ± 16.8 |
| Random forest | SAE | G08 | 0.08518 ± 0.00327 | 0.1444 ± 0.00568 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1135 ± 6.69 | 2875 ± 56.2 |
| Random forest | TC | G08 | 0.008316 ± 0.00428 | 0.01251 ± 0.00691 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1133 ± 8.21 | 2832 ± 67.4 |
| Random forest | Output-aware SAE | G05 | 0.02179 ± 0.0139 | 0.02435 ± 0.0158 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.538e+06 ± 0 | 949 ± 23 | 2237 ± 14.4 |
| Random forest | JOINT | G05 | 0.004292 ± 0.000628 | 0.004716 ± 0.000642 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.538e+06 ± 0 | 981.8 ± 14.6 | 2386 ± 24.5 |
| Random forest | JOINT_logits | G08 | 0.05124 ± 0.00407 | 0.08862 ± 0.00643 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1232 ± 15.9 | 3204 ± 248 |
| Extra Trees | RAW | G01 | 0.1365 ± 0.00556 | 0.1951 ± 0.00744 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.051e+07 ± 0 | 1100 ± 10.6 | 1900 ± 22.1 |
| Extra Trees | SAE | G01 | 0.1445 ± 0.0103 | 0.192 ± 0.0147 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1155 ± 8.03 | 2867 ± 47.8 |
| Extra Trees | TC | G01 | 0.01152 ± 0.00599 | 0.01489 ± 0.00815 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1138 ± 3.01 | 2866 ± 39.4 |
| Extra Trees | Output-aware SAE | G03 | 0.03527 ± 0.0162 | 0.0365 ± 0.0167 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.538e+06 ± 0 | 950.6 ± 11.3 | 2258 ± 13.4 |
| Extra Trees | JOINT | G03 | 0.007937 ± 0.00143 | 0.008155 ± 0.00144 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.538e+06 ± 0 | 992.9 ± 6.8 | 2391 ± 25.5 |
| Extra Trees | JOINT_logits | G01 | 0.1008 ± 0.0073 | 0.1294 ± 0.00971 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1250 ± 23.6 | 3088 ± 103 |
| Separate tree per output | RAW | G11 | 0.2058 ± 0.0296 | 0.2311 ± 0.034 | 2046 ± 0 | 1.473e+05 ± 0 | 1.76e+05 ± 0 | 232 ± 4.15 | 330 ± 3.83 |
| Separate tree per output | SAE | G11 | 0.2169 ± 0.0108 | 0.248 ± 0.0125 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 273.8 ± 1.78 | 1294 ± 11.2 |
| Separate tree per output | TC | G11 | 0.01669 ± 0.00968 | 0.02118 ± 0.0126 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 274 ± 0.825 | 1227 ± 36.9 |
| Separate tree per output | Output-aware SAE | G11 | 0.005939 ± 0.00134 | 0.007043 ± 0.00164 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 278.5 ± 1.85 | 1326 ± 53.4 |
| Separate tree per output | JOINT | G11 | 0.003079 ± 0.000722 | 0.003534 ± 0.000825 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 288.5 ± 4.2 | 1394 ± 19.3 |
| Separate tree per output | JOINT_logits | G11 | 0.1111 ± 0.0107 | 0.1303 ± 0.012 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 295.6 ± 7.47 | 1364 ± 51.5 |
| Linear readout (ridge) | RAW | G02 | 7.834e-09 ± 6.94e-10 | 7.761e-09 ± 4.4e-10 | 0 ± 0 | 4112 ± 0 | 3.278e+04 ± 0 | 129.4 ± 1.68 | 245.2 ± 5.31 |
| Linear readout (ridge) | SAE | G02 | 0.005111 ± 0.00074 | 0.005136 ± 0.000725 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 173.2 ± 1.15 | 1206 ± 5.13 |
| Linear readout (ridge) | TC | G02 | 0.002399 ± 0.00147 | 0.002514 ± 0.00154 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 173.3 ± 0.888 | 1155 ± 29.4 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.0008724 ± 0.000279 | 0.0009071 ± 0.000295 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 176.5 ± 2.86 | 1221 ± 17.7 |
| Linear readout (ridge) | JOINT | G02 | 0.001905 ± 0.00033 | 0.001904 ± 0.000332 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 184.1 ± 3.13 | 1311 ± 18 |
| Linear readout (ridge) | JOINT_logits | G02 | 0.0004506 ± 0.000285 | 0.0004833 ± 0.000299 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 189.2 ± 6.04 | 1308 ± 22.5 |

</details>

<details><summary>Majority T4 · Input x · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G07 | 0.5009 ± 0.00297 | 0.5768 ± 0.00729 | 2047 ± 0 | 1.638e+05 ± 0 | 1.638e+05 ± 0 | 106.6 ± 0.885 | 119.2 ± 4 |
| CART | SAE | G07 | 0.4348 ± 0.013 | 0.5669 ± 0.0188 | 2047 ± 0 | 1.638e+05 ± 0 | 2.212e+05 ± 0 | 165.1 ± 1.72 | 575.1 ± 9.2 |
| CART | TC | G06 | 0 ± 0 | 0.1793 ± 0.0106 | 2e+05 ± 0 | 1.6e+07 ± 0 | 1.606e+07 ± 0 | 160.4 ± 1.62 | 697.1 ± 116 |
| CART | Output-aware SAE | G07 | 0.3903 ± 0.0092 | 0.5102 ± 0.0151 | 2047 ± 0 | 1.638e+05 ± 0 | 2.212e+05 ± 0 | 166.3 ± 1.23 | 520.7 ± 14.2 |
| CART | JOINT | G07 | 0.1538 ± 0.0155 | 0.2061 ± 0.0188 | 2047 ± 0 | 1.638e+05 ± 0 | 2.212e+05 ± 0 | 156.4 ± 5.9 | 611.2 ± 93.7 |
| CART | JOINT_logits | G07 | 0.1545 ± 0.0139 | 0.2089 ± 0.0145 | 2047 ± 0 | 1.638e+05 ± 0 | 2.212e+05 ± 0 | 158.8 ± 6.26 | 574.1 ± 12.8 |
| Random forest | RAW | G08 | 0.3149 ± 0.00202 | 0.408 ± 0.00343 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.048e+07 ± 0 | 1160 ± 68.8 | 1714 ± 13.5 |
| Random forest | SAE | G08 | 0.2479 ± 0.00599 | 0.4205 ± 0.00846 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1192 ± 7.34 | 2403 ± 16.4 |
| Random forest | TC | G08 | 0.04887 ± 0.00346 | 0.09742 ± 0.00539 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1218 ± 18.5 | 2565 ± 244 |
| Random forest | Output-aware SAE | G08 | 0.2415 ± 0.00752 | 0.4098 ± 0.00976 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1227 ± 10.2 | 2428 ± 33.9 |
| Random forest | JOINT | G08 | 0.06973 ± 0.00176 | 0.1362 ± 0.0038 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1176 ± 42.5 | 2366 ± 51.7 |
| Random forest | JOINT_logits | G08 | 0.05846 ± 0.00303 | 0.1137 ± 0.00501 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1161 ± 22.3 | 2430 ± 221 |
| Extra Trees | RAW | G01 | 0.2988 ± 0.00135 | 0.4 ± 0.00408 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.048e+07 ± 0 | 1127 ± 18.2 | 1734 ± 4.97 |
| Extra Trees | SAE | G01 | 0.3409 ± 0.00778 | 0.4592 ± 0.00832 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1207 ± 8.99 | 2384 ± 20.4 |
| Extra Trees | TC | G01 | 0.09184 ± 0.00343 | 0.1387 ± 0.00527 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1221 ± 13.1 | 2552 ± 231 |
| Extra Trees | Output-aware SAE | G01 | 0.3451 ± 0.0136 | 0.4516 ± 0.017 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1239 ± 13.4 | 2472 ± 97.8 |
| Extra Trees | JOINT | G01 | 0.1184 ± 0.00217 | 0.1756 ± 0.00439 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1204 ± 101 | 2341 ± 55.2 |
| Extra Trees | JOINT_logits | G01 | 0.1051 ± 0.00324 | 0.1555 ± 0.0047 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.054e+07 ± 0 | 1199 ± 103 | 2349 ± 49.6 |
| Separate tree per output | RAW | G11 | 0.5716 ± 0.00505 | 0.6174 ± 0.00504 | 2046 ± 0 | 1.473e+05 ± 0 | 1.473e+05 ± 0 | 207.2 ± 6.47 | 225.8 ± 2.82 |
| Separate tree per output | SAE | G11 | 0.5039 ± 0.0135 | 0.5811 ± 0.0154 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 266.1 ± 2.55 | 743.6 ± 9.42 |
| Separate tree per output | TC | G11 | 0.1807 ± 0.00928 | 0.2087 ± 0.00897 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 264.6 ± 5.04 | 742 ± 5.41 |
| Separate tree per output | Output-aware SAE | G11 | 0.4452 ± 0.0126 | 0.5145 ± 0.0168 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 271.7 ± 3.49 | 685.8 ± 22.6 |
| Separate tree per output | JOINT | G11 | 0.198 ± 0.0169 | 0.2299 ± 0.0195 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 258.8 ± 7.28 | 739.6 ± 11.3 |
| Separate tree per output | JOINT_logits | G11 | 0.2044 ± 0.0152 | 0.2367 ± 0.0166 | 2046 ± 0 | 1.473e+05 ± 0 | 2.048e+05 ± 0 | 273.4 ± 24.5 | 727.7 ± 10.7 |
| Linear readout (ridge) | RAW | G02 | 0.3606 ± 0.0029 | 0.3569 ± 0.00339 | 0 ± 0 | 448 ± 0 | 448 ± 0 | 102.1 ± 0.6 | 113.2 ± 2.68 |
| Linear readout (ridge) | SAE | G02 | 0.3597 ± 0.00281 | 0.3564 ± 0.0032 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 162.2 ± 4.13 | 664.3 ± 12.3 |
| Linear readout (ridge) | TC | G02 | 0.01186 ± 0.00143 | 0.01395 ± 0.00175 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 159.5 ± 5.76 | 711.1 ± 94.2 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.3591 ± 0.00248 | 0.3557 ± 0.00294 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 161.9 ± 0.812 | 632.6 ± 16.1 |
| Linear readout (ridge) | JOINT | G02 | 0.03693 ± 0.0023 | 0.03903 ± 0.0022 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 154.1 ± 5.68 | 659.6 ± 22.7 |
| Linear readout (ridge) | JOINT_logits | G02 | 0.02148 ± 0.00271 | 0.02285 ± 0.00297 | 0 ± 0 | 8208 ± 0 | 6.566e+04 ± 0 | 152.1 ± 4.36 | 679.3 ± 62.7 |

</details>

<details><summary>Majority T4 · First hidden activation h1 · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G07 | 0.2611 ± 0.0612 | 0.3503 ± 0.0814 | 2047 ± 0 | 1.638e+05 ± 0 | 1.924e+05 ± 0 | 129.7 ± 1.85 | 213.4 ± 2.53 |
| CART | SAE | G07 | 0.3172 ± 0.0421 | 0.4207 ± 0.0459 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 191.1 ± 8.96 | 1667 ± 235 |
| CART | TC | G07 | 0.08986 ± 0.0188 | 0.1343 ± 0.0276 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 213 ± 25 | 1841 ± 959 |
| CART | Output-aware SAE | G07 | 0.1088 ± 0.00844 | 0.1578 ± 0.0115 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 194.2 ± 15.3 | 1696 ± 386 |
| CART | JOINT | G07 | 0.01096 ± 0.0009 | 0.01506 ± 0.000997 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 200 ± 2.61 | 1363 ± 89.5 |
| CART | JOINT_logits | G07 | 0.02237 ± 0.00382 | 0.03236 ± 0.00627 | 2047 ± 0 | 1.638e+05 ± 0 | 7.198e+05 ± 0 | 201.9 ± 4.99 | 1341 ± 71.3 |
| Random forest | RAW | G08 | 0.1134 ± 0.0147 | 0.2255 ± 0.0325 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.051e+07 ± 0 | 1082 ± 14.1 | 1851 ± 25.4 |
| Random forest | SAE | G08 | 0.1732 ± 0.0115 | 0.31 ± 0.0171 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1428 ± 338 | 5018 ± 1.81e+03 |
| Random forest | TC | G08 | 0.04217 ± 0.0055 | 0.08776 ± 0.0106 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1697 ± 280 | 5135 ± 1.4e+03 |
| Random forest | Output-aware SAE | G08 | 0.08193 ± 0.00776 | 0.1545 ± 0.0147 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1582 ± 303 | 5525 ± 2.43e+03 |
| Random forest | JOINT | G08 | 0.006943 ± 0.00092 | 0.01201 ± 0.00177 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1274 ± 50.4 | 6249 ± 2.01e+03 |
| Random forest | JOINT_logits | G05 | 0.03214 ± 0.00572 | 0.03733 ± 0.00657 | 1.228e+04 ± 0 | 9.821e+05 ± 0 | 1.538e+06 ± 0 | 1064 ± 95.5 | 3063 ± 802 |
| Extra Trees | RAW | G01 | 0.1787 ± 0.0116 | 0.2658 ± 0.017 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.051e+07 ± 0 | 1087 ± 8.8 | 1867 ± 13.2 |
| Extra Trees | SAE | G01 | 0.2602 ± 0.0106 | 0.3599 ± 0.0144 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1413 ± 347 | 6674 ± 2.17e+03 |
| Extra Trees | TC | G01 | 0.06243 ± 0.00647 | 0.1019 ± 0.00962 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1530 ± 297 | 6232 ± 2.13e+03 |
| Extra Trees | Output-aware SAE | G01 | 0.1453 ± 0.0116 | 0.204 ± 0.0161 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1562 ± 333 | 5924 ± 1.83e+03 |
| Extra Trees | JOINT | G01 | 0.01276 ± 0.00195 | 0.0188 ± 0.00315 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1302 ± 56.6 | 6313 ± 2e+03 |
| Extra Trees | JOINT_logits | G01 | 0.0393 ± 0.00354 | 0.0607 ± 0.00577 | 1.311e+05 ± 0 | 1.048e+07 ± 0 | 1.104e+07 ± 0 | 1343 ± 59.7 | 5886 ± 1.93e+03 |
| Separate tree per output | RAW | G11 | 0.3168 ± 0.0617 | 0.3672 ± 0.0724 | 2046 ± 0 | 1.473e+05 ± 0 | 1.76e+05 ± 0 | 224.5 ± 3.56 | 333.4 ± 3.96 |
| Separate tree per output | SAE | G11 | 0.3768 ± 0.0489 | 0.4386 ± 0.0522 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 293.2 ± 16.5 | 1899 ± 470 |
| Separate tree per output | TC | G11 | 0.112 ± 0.0226 | 0.1436 ± 0.0279 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 302.7 ± 19.3 | 1941 ± 538 |
| Separate tree per output | Output-aware SAE | G11 | 0.1366 ± 0.0107 | 0.167 ± 0.0105 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 298.7 ± 12.7 | 1980 ± 440 |
| Separate tree per output | JOINT | G11 | 0.01272 ± 0.00116 | 0.01591 ± 0.00132 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 309.4 ± 4.65 | 1532 ± 154 |
| Separate tree per output | JOINT_logits | G11 | 0.02706 ± 0.00507 | 0.03586 ± 0.0068 | 2046 ± 0 | 1.473e+05 ± 0 | 7.033e+05 ± 0 | 315.8 ± 5.16 | 1484 ± 62.6 |
| Linear readout (ridge) | RAW | G02 | 0.1264 ± 0.00883 | 0.1259 ± 0.00824 | 0 ± 0 | 4112 ± 0 | 3.278e+04 ± 0 | 127.1 ± 0.644 | 249.3 ± 4.47 |
| Linear readout (ridge) | SAE | G02 | 0.1324 ± 0.00889 | 0.1319 ± 0.00836 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 183 ± 6.58 | 1928 ± 478 |
| Linear readout (ridge) | TC | G02 | 0.02316 ± 0.0016 | 0.02826 ± 0.00222 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 205.6 ± 33.1 | 1927 ± 485 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.1251 ± 0.011 | 0.1239 ± 0.0107 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 183.4 ± 8.22 | 1820 ± 462 |
| Linear readout (ridge) | JOINT | G02 | 0.01248 ± 0.00198 | 0.01274 ± 0.00205 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 195.9 ± 3.08 | 1437 ± 98.5 |
| Linear readout (ridge) | JOINT_logits | G02 | 0.002081 ± 0.000125 | 0.002913 ± 0.000217 | 0 ± 0 | 8208 ± 0 | 5.642e+05 ± 0 | 199.9 ± 8.92 | 1521 ± 151 |

</details>

<details><summary>Absolute value · Input x · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G04 | 0.7865 ± 0 | 0.7924 ± 0 | 255 ± 0 | 1.469e+05 ± 0 | 1.469e+05 ± 0 | 102 ± 1.02 | 125.5 ± 0.755 |
| CART | SAE | G04 | 0.7863 ± 0.000398 | 0.7918 ± 0.000404 | 255 ± 0 | 1.469e+05 ± 0 | 2.137e+05 ± 0 | 152.9 ± 2.26 | 373.1 ± 1.93 |
| CART | TC | G04 | 0.7862 ± 0.00028 | 0.7921 ± 0.000829 | 255 ± 0 | 1.469e+05 ± 0 | 2.137e+05 ± 0 | 154.4 ± 1.19 | 372.9 ± 4.49 |
| CART | Output-aware SAE | G04 | 0.7865 ± 0.00039 | 0.7921 ± 0.000532 | 255 ± 0 | 1.469e+05 ± 0 | 2.137e+05 ± 0 | 153.9 ± 1.09 | 374.9 ± 7.52 |
| CART | JOINT | G04 | 0.7863 ± 0.000169 | 0.792 ± 0.000712 | 255 ± 0 | 1.469e+05 ± 0 | 2.137e+05 ± 0 | 156.4 ± 0.559 | 377.4 ± 3.75 |
| Random forest | RAW | G08 | 0.416 ± 0.00106 | 0.4924 ± 0.00142 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.549e+07 ± 0 | 1058 ± 9.61 | 3623 ± 1.86e+03 |
| Random forest | SAE | G08 | 0.4251 ± 0.00188 | 0.5029 ± 0.00213 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.556e+07 ± 0 | 1134 ± 5.15 | 3533 ± 1.35e+03 |
| Random forest | TC | G08 | 0.4242 ± 0.00346 | 0.5012 ± 0.00399 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.556e+07 ± 0 | 1160 ± 14.5 | 2959 ± 1.02e+03 |
| Random forest | Output-aware SAE | G08 | 0.4247 ± 0.00229 | 0.5026 ± 0.00281 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.556e+07 ± 0 | 1152 ± 16.4 | 3231 ± 676 |
| Random forest | JOINT | G08 | 0.4218 ± 0.00179 | 0.4988 ± 0.00201 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.556e+07 ± 0 | 1146 ± 7.36 | 3064 ± 1.05e+03 |
| Extra Trees | RAW | G01 | 0.4082 ± 0.00128 | 0.4801 ± 0.00152 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.549e+07 ± 0 | 1068 ± 16.4 | 4245 ± 2.25e+03 |
| Extra Trees | SAE | G01 | 0.4142 ± 0.00122 | 0.4887 ± 0.00121 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.556e+07 ± 0 | 1146 ± 12.5 | 3531 ± 1.18e+03 |
| Extra Trees | TC | G01 | 0.4116 ± 0.00181 | 0.486 ± 0.00176 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.556e+07 ± 0 | 1174 ± 21 | 2563 ± 99.3 |
| Extra Trees | Output-aware SAE | G01 | 0.4138 ± 0.00191 | 0.4883 ± 0.00249 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.556e+07 ± 0 | 1168 ± 16.2 | 3540 ± 682 |
| Extra Trees | JOINT | G01 | 0.41 ± 0.00152 | 0.4845 ± 0.00182 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.556e+07 ± 0 | 1158 ± 11.8 | 3658 ± 1.08e+03 |
| Separate tree per output | RAW | G11 | 0.005231 ± 0 | 0.0053 ± 0 | 1984 ± 0 | 1.428e+05 ± 0 | 1.428e+05 ± 0 | 5707 ± 341 | 6240 ± 376 |
| Separate tree per output | SAE | G11 | 0.01008 ± 0.000685 | 0.01063 ± 0.000807 | 1984 ± 0 | 1.428e+05 ± 0 | 2.097e+05 ± 0 | 5665 ± 181 | 7023 ± 268 |
| Separate tree per output | TC | G11 | 0.006341 ± 9.98e-05 | 0.006567 ± 0.000189 | 1984 ± 0 | 1.428e+05 ± 0 | 2.097e+05 ± 0 | 5683 ± 218 | 6892 ± 101 |
| Separate tree per output | Output-aware SAE | G11 | 0.01002 ± 0.000615 | 0.01055 ± 0.000737 | 1984 ± 0 | 1.428e+05 ± 0 | 2.097e+05 ± 0 | 5514 ± 40.3 | 7050 ± 200 |
| Separate tree per output | JOINT | G11 | 0.005711 ± 0.000177 | 0.005822 ± 0.000183 | 1984 ± 0 | 1.428e+05 ± 0 | 2.097e+05 ± 0 | 5624 ± 90.6 | 7050 ± 204 |
| Linear readout (ridge) | RAW | G10 | 0.9992 ± 0 | 1.003 ± 0 | 0 ± 0 | 3.328e+04 ± 0 | 3.328e+04 ± 0 | 98 ± 1.21 | 162.4 ± 2.1 |
| Linear readout (ridge) | SAE | G02 | 0.005527 ± 0.000777 | 0.005686 ± 0.000928 | 0 ± 0 | 1.316e+05 ± 0 | 1.984e+05 ± 0 | 152.6 ± 1.29 | 558.8 ± 4.65 |
| Linear readout (ridge) | TC | G02 | 0.0007603 ± 7.74e-05 | 0.0007919 ± 8.76e-05 | 0 ± 0 | 1.316e+05 ± 0 | 1.984e+05 ± 0 | 154.3 ± 1.86 | 554.3 ± 4.61 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.005442 ± 0.000804 | 0.0056 ± 0.000947 | 0 ± 0 | 1.316e+05 ± 0 | 1.984e+05 ± 0 | 157.6 ± 4.02 | 555.5 ± 4.18 |
| Linear readout (ridge) | JOINT | G02 | 0.0003018 ± 0.000136 | 0.0003041 ± 0.000134 | 0 ± 0 | 1.316e+05 ± 0 | 1.984e+05 ± 0 | 156.4 ± 1.86 | 552.2 ± 2.07 |

</details>

<details><summary>Absolute value · First hidden activation h1 · FIT, validation and deployment</summary>

| Readout | Features | Key | FIT NMSE | Validation NMSE | Nodes | Readout bytes | Total bytes | µs, batch 1 | µs, batch 256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| CART | RAW | G04 | 0.7862 ± 0 | 0.7921 ± 6.74e-06 | 255 ± 0 | 1.469e+05 ± 0 | 2.134e+05 ± 0 | 129.8 ± 0.947 | 261.4 ± 1.52 |
| CART | SAE | G04 | 0.7852 ± 0.00123 | 0.7907 ± 0.00162 | 255 ± 0 | 1.469e+05 ± 0 | 4.776e+05 ± 0 | 177.6 ± 1.35 | 743.1 ± 3.68 |
| CART | TC | G07 | 0.7164 ± 0.000354 | 0.7296 ± 0.000625 | 417.8 ± 1.1 | 2.407e+05 ± 631 | 5.714e+05 ± 631 | 177.8 ± 0.853 | 730.4 ± 2.9 |
| CART | Output-aware SAE | G07 | 0.7442 ± 0.00387 | 0.7525 ± 0.00342 | 364.2 ± 7.82 | 2.098e+05 ± 4.51e+03 | 5.405e+05 ± 4.51e+03 | 178 ± 1.69 | 733.6 ± 2.27 |
| CART | JOINT | G07 | 0.7494 ± 0.00373 | 0.7574 ± 0.00494 | 336.2 ± 15 | 1.937e+05 ± 8.64e+03 | 5.244e+05 ± 8.64e+03 | 176.3 ± 1.9 | 733.7 ± 1.58 |
| Random forest | RAW | G08 | 0.422 ± 0.000759 | 0.5008 ± 0.00082 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.555e+07 ± 0 | 1089 ± 3.73 | 2338 ± 16.8 |
| Random forest | SAE | G08 | 0.429 ± 0.00267 | 0.508 ± 0.00326 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.582e+07 ± 0 | 1175 ± 4.82 | 2971 ± 249 |
| Random forest | TC | G08 | 0.3469 ± 0.00191 | 0.4122 ± 0.00244 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.582e+07 ± 0 | 1206 ± 8.88 | 3715 ± 364 |
| Random forest | Output-aware SAE | G08 | 0.4283 ± 0.00629 | 0.5045 ± 0.00775 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.582e+07 ± 0 | 1160 ± 15 | 2747 ± 74.4 |
| Random forest | JOINT | G08 | 0.4319 ± 0.0028 | 0.5081 ± 0.00326 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.582e+07 ± 0 | 1156 ± 10.1 | 2692 ± 14 |
| Extra Trees | RAW | G01 | 0.4115 ± 0.000585 | 0.4871 ± 0.000593 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.555e+07 ± 0 | 1100 ± 4.79 | 2376 ± 25.6 |
| Extra Trees | SAE | G01 | 0.4265 ± 0.00275 | 0.5033 ± 0.00331 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.582e+07 ± 0 | 1182 ± 4.77 | 3588 ± 1.08e+03 |
| Extra Trees | TC | G01 | 0.3481 ± 0.00243 | 0.4107 ± 0.0027 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.582e+07 ± 0 | 1216 ± 8.47 | 2867 ± 300 |
| Extra Trees | Output-aware SAE | G01 | 0.4068 ± 0.0054 | 0.4792 ± 0.00669 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.582e+07 ± 0 | 1165 ± 8.25 | 3345 ± 755 |
| Extra Trees | JOINT | G01 | 0.4157 ± 0.00406 | 0.4886 ± 0.00442 | 1.311e+05 ± 0 | 7.549e+07 ± 0 | 7.582e+07 ± 0 | 1166 ± 18.3 | 2744 ± 26.3 |
| Separate tree per output | RAW | G11 | 0.005231 ± 0 | 0.0053 ± 6.99e-08 | 1984 ± 0 | 1.428e+05 ± 0 | 2.094e+05 ± 0 | 5380 ± 25.5 | 6592 ± 52.4 |
| Separate tree per output | SAE | G11 | 0.009569 ± 0.000856 | 0.009873 ± 0.000815 | 1984 ± 0 | 1.428e+05 ± 0 | 4.736e+05 ± 0 | 5531 ± 42.1 | 7215 ± 15.5 |
| Separate tree per output | TC | G11 | 0.0026 ± 0.000224 | 0.002707 ± 0.000237 | 1984 ± 0 | 1.428e+05 ± 0 | 4.736e+05 ± 0 | 5570 ± 56.7 | 7320 ± 141 |
| Separate tree per output | Output-aware SAE | G11 | 0.007083 ± 0.000511 | 0.007308 ± 0.000566 | 1984 ± 0 | 1.428e+05 ± 0 | 4.736e+05 ± 0 | 5621 ± 26.9 | 7406 ± 160 |
| Separate tree per output | JOINT | G11 | 0.008689 ± 0.000738 | 0.009019 ± 0.000764 | 1984 ± 0 | 1.428e+05 ± 0 | 4.736e+05 ± 0 | 5500 ± 45.8 | 7142 ± 37.1 |
| Linear readout (ridge) | RAW | G02 | 7.696e-07 ± 0 | 8.055e-07 ± 0 | 0 ± 0 | 1.316e+05 ± 0 | 1.981e+05 ± 0 | 128 ± 0.894 | 444.6 ± 2.21 |
| Linear readout (ridge) | SAE | G02 | 0.0005854 ± 0.000191 | 0.0005873 ± 0.00019 | 0 ± 0 | 1.316e+05 ± 0 | 4.623e+05 ± 0 | 175.4 ± 2.13 | 917.2 ± 5.51 |
| Linear readout (ridge) | TC | G02 | 5.24e-05 ± 8.35e-06 | 5.45e-05 ± 8.37e-06 | 0 ± 0 | 1.316e+05 ± 0 | 4.623e+05 ± 0 | 178.1 ± 2.13 | 917.3 ± 3.69 |
| Linear readout (ridge) | Output-aware SAE | G02 | 0.0004292 ± 7.21e-05 | 0.0004299 ± 7.18e-05 | 0 ± 0 | 1.316e+05 ± 0 | 4.623e+05 ± 0 | 175.9 ± 2.19 | 919.8 ± 5.63 |
| Linear readout (ridge) | JOINT | G02 | 0.0001658 ± 2.62e-05 | 0.0001682 ± 2.6e-05 | 0 ± 0 | 1.316e+05 ± 0 | 4.623e+05 ± 0 | 173.4 ± 0.908 | 918.6 ± 6.79 |

</details>


## Provenance

- Training run `20261214t205336z-2e1e8800-79ed-4b9f-b1cc-4991cfd25036` on tree-readouts-v1 · [Training commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/5aa46341751058041dbc43e0e480438bd246783d) `5aa46341751058041dbc43e0e480438bd246783d`
- Report `20261215t023008z-c62b0fff-3291-41ff-b714-407f5c856a76` · [Plotting commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/e93b133b40b70786b447d991fe22a2887cc0c187) `e93b133b40b70786b447d991fe22a2887cc0c187`
- [Configuration](https://github.com/rana-shahout/mlp-feature-circuits/blob/5aa46341751058041dbc43e0e480438bd246783d/configs/framework/tree-readouts-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/e93b133b40b70786b447d991fe22a2887cc0c187/src/framework/direction1/tree_readouts/presentation.py)

<!-- managed-research-gallery {"date": "2026-12-15", "images": {"absolute-value-bytes.png": "496785e3b27d79246396535de15192de781c91fde15ba3b886bedc8a1955594d", "absolute-value-gap.png": "c5461e3565ae48bbd6cf31cc5e5ae8504c20c0a5ebb90f9a7106e17b87802d1e", "absolute-value-latency.png": "2636754ac2c32eb553e9408ee40d73c171f70b334de91140636a1d766ba8f0f2", "absolute-value-nodes.png": "9d1e40c5592afe8681f3ef9daad9b8e2ed1d9eca72c3b6b03d09fddbc58f58bd", "absolute-value-rmse-h1.png": "895a8b0dfeeb6cc266339f95a6ea44bd6d5a0a916aff256d7467f7d89ad880e3", "absolute-value-rmse-x.png": "9b74f1427f9de30a279f9e9ec1ffb555de22056a46f0ac0ed44397e7f2604101", "absolute-value-rmse.png": "97b50ad4ff01e2b2eb1ba5dcda2c72c80d79164673c563198cd375ec38aa0642", "absolute-value-task-h1.png": "8aa2052311ae0790c10677249460414ab327592070bffb83d807a2d8f00edb67", "absolute-value-task-x.png": "a3c7da2de23acb7b0922c4ed738a84b3a98352caeb75d8a840342a6316b56e51", "absolute-value-task.png": "2daed9affc5b31bed5104f27eb9eedd6f8def66dfddac572e28804cde31b50a4", "dnf-bytes.png": "e9c8cce5ee09cf2421fb6e8883ef4de7d5c05edb419da710a10a3e9795189174", "dnf-gap.png": "13c21aafa53e543355c5278e051cb53a1206eea0c392b4e213a209563d51a1ee", "dnf-latency.png": "8e4d36f6eef2d6ae27875f2517e2059a3f6cc690fdce5bdf5627d46241bf2fd9", "dnf-nodes.png": "21f6d8867decf83019028c519f252d0a7aabd3d0cdeddf2df8ee0cda3e1431ac", "dnf-rmse-h1.png": "7916dd089a4a1242cf6b1ad459118418d99ad7c55f5bbc223835972689e4863c", "dnf-rmse-x.png": "9df7d6eea1c0c5cad05a3d10a41e080fe7bcfd156acce9628bfd98a6e59f7453", "dnf-rmse.png": "911d2f678d49490720632cc269e1b008fc8f0e4a282999b4276d29636f543735", "dnf-task-h1.png": "abde4df71ebe933ee13deb28c056f1a80d8320aedb3b6d487d057fa1fa1e5e74", "dnf-task-x.png": "e0391406cc04c7dea09373335cf10131bb6a54779853c142122a2bdb7ed6fb2d", "dnf-task.png": "9364cb634ce8045aeb5702471a196ae12856e77a41b3062b017fb2aa9a61caa0", "majority-t4-bytes.png": "0134e83ff00556afd0fdb8449cb6e5c12bd5af4ba1708f56a58440ee6e87e9d3", "majority-t4-gap.png": "37a117b1b1a6c57c9b051ce5e2d3509bdbd8655634e8bfa5f8f4e52dea06e3be", "majority-t4-latency.png": "1fbcb354efc0f59a74f7bcf786be3106560296af2884b2cc12871f60c4b55138", "majority-t4-nodes.png": "17d9457f66b38e2f177f02111526acf9b8602c25262502f9571de1e53eb049f7", "majority-t4-rmse-h1.png": "07182e0ea4dc0d84e6f3c8d428b49733d6d6ca70821f165de67a1829406a0ba6", "majority-t4-rmse-x.png": "a7a90fab19bde4d65c50d9ac24350e28c7636c7bcb30b726c19de7645bfd782d", "majority-t4-rmse.png": "4951bcbef908686ade954785ba121dcf40d87c8b4693827d77b256e62a712fda", "majority-t4-task-h1.png": "255f4a9892b2ee9b4d2ef35018d7557faf982a96a0c88f4e545a6169b6129244", "majority-t4-task-x.png": "7a02835a6714f5a4d592ab99b5632425e070604c2a24a9c133da769517662b7c", "majority-t4-task.png": "3d725b23dc869da64e72f250123eb61dd5eea1eee8b728ad25efea97a10b390a", "mnist-bytes.png": "b24cdec2390642efb88733c1c867c4e9fc66299e04a39e7f56ff14119198dc98", "mnist-gap.png": "e7f3f93dcfe97fcc4a14843ebb37b74cdf284f1a8ee3ef3289a51129937f581b", "mnist-latency.png": "e74f5328ea18b33c877de2134e05ed33d1979c5372cef08ca9329ba2b7fca97e", "mnist-nodes.png": "a45dfd64623e58d43282bed2ac2530e3d0a247e8fc44201b4e654915ca9704bd", "mnist-rmse-h1.png": "e07f104842318cd9fb04be7c8e332c13d25a861df17c8ea157c9ce63d129ea12", "mnist-rmse-x.png": "6d8d24f81894dfda93de84ef4ef765b6cc07ab6da0ffde55f57fb1d34464748a", "mnist-rmse.png": "29c9b7c6b393dbec042b06547658c085e3aca2fd54d793b3169e03e2818b17d4", "mnist-task-h1.png": "e63d169e25609ad169b0f6ca72a3e7cd30e3a0d56787792e4ae934ddfedda97e", "mnist-task-x.png": "94f1e0ceaff6fdcfa2f382e447e659909c9e5a1a4d793ece8ab746f6372171df", "mnist-task.png": "560852f98625a788eb0a4662937784bff7fdf7fc56dcafe98046d8c293dfd592", "recursive-majority-bytes.png": "09eadd8de79614f4a8c0ac0764c5015852a1be1b11ff9d4784386c6f0934ca72", "recursive-majority-gap.png": "7c890cac72dca9c555073dbc1a1351ebe8cd91830e50f549c9f00c7fdcae6480", "recursive-majority-latency.png": "3ccbd268f71cc2da178cba22c86d3913d6857c0146e420f8b8718b91dcda0ba4", "recursive-majority-nodes.png": "17afd59539d66bdb4a6868f6ff717a1581d82b35b0bbd99b32ee572053be6a07", "recursive-majority-rmse-h1.png": "1d1812a9a858d7ed272644cbf01690120a5f944c3346580ed459f4ce52a52314", "recursive-majority-rmse-x.png": "0a255f4fbd0454594af0ee85476708cbc4661c3eb97eb0c4604001307e82f72f", "recursive-majority-rmse.png": "c2a591bb80090b69be2427bc7edb6ce49d05fffe2e2c9c944d204d8830c53bc3", "recursive-majority-task-h1.png": "35b833e03d040ff10ce7d3d02131cf95cc8df9ca5b91e1097112f9d5c65f6409", "recursive-majority-task-x.png": "b048ebc6b59cfe299692b0f0c96bedd5d41231f0fdc1c53c861abf2ae5d0cbc3", "recursive-majority-task.png": "97539d81c2086d5eecf97cb694687c6e40d6f4bc1b03db01b8fa62b7e500bdec"}, "protocol": "tree-readouts-v1", "run": "20261215t023008z-c62b0fff-3291-41ff-b714-407f5c856a76", "sha": "e93b133b40b70786b447d991fe22a2887cc0c187", "source_run": "20261214t205336z-2e1e8800-79ed-4b9f-b1cc-4991cfd25036", "training_commit": "5aa46341751058041dbc43e0e480438bd246783d"} -->
