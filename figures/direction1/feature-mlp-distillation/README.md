# Frozen features and small MLPs

[All studies](../../README.md)

**DNF, MNIST and recursive majority (T4)** · Completed 2026-12-15 UTC · Five paired replicas · Mean ± sample SD

The top panel shows task accuracy (higher is better). The bottom shows teacher-logit RMSE (zero is ideal). Each dot is one fitted student G, averaged over five paired replicas on previously assessed TEST data. These results are exploratory.

**Linear** means a fresh G(z) = Az + b with no hidden layer. The frozen encoder can still be nonlinear. A single number is one hidden width. Brackets give successive widths. Spacing is categorical and carries no compute scale. Lines connect only evaluated one-hidden-layer points within each method.

Thin bars show one sample SD. Triangles mark intervals truncated at 0 or 100% accuracy or zero RMSE. The tables retain the unclipped means and SDs. The dashed line shows teacher accuracy. Behavior qualification uses locked validation means, requiring ≥99% agreement and accuracy no more than 0.5 percentage points below the teacher.

## Main results · Input x

### DNF · 2-layer teacher

![DNF — Input x accuracy and teacher-logit RMSE](dnf-x.png)

- By G parameter count, **TC [1]** and **JOINT_logits Linear** were the smallest tested students to qualify for their respective methods.
- TC [1] reached 99.994% accuracy and 2.79 RMSE. JOINT_logits Linear reached 100.000% accuracy and 0.67 RMSE. Accuracy was nearly identical, while logit error differed.

### MNIST · 2-layer teacher

![MNIST — Input x accuracy and teacher-logit RMSE](mnist-x.png)

- By G parameter count, **RAW [128]** and **Output-aware SAE [256]** were the smallest tested students to qualify for their respective methods.
- RAW [128] reached 97.582% accuracy and 0.549 RMSE. Output-aware SAE [256] reached 97.758% accuracy and 0.716 RMSE. Higher accuracy came with higher logit error.

### Recursive majority · 4-layer teacher

![Recursive majority — Input x accuracy and teacher-logit RMSE](recursive-majority-x.png)

- By G parameter count, **TC [1]** and **RAW [64, 16]** were the smallest tested students to qualify for their respective methods.
- TC [1] reached 99.994% accuracy and 6.56 RMSE. RAW [64, 16] reached 99.646% accuracy and 4.48 RMSE. Higher accuracy came with higher logit error.

SAE was evaluated with a linear readout and deeper students only. No one-hidden-layer SAE points were measured here.

## Secondary results: h1

<details><summary>Show first hidden activation results</summary>

### DNF · 2-layer teacher

![DNF — First hidden activation h1 accuracy and teacher-logit RMSE](dnf-h1.png)

### MNIST · 2-layer teacher

![MNIST — First hidden activation h1 accuracy and teacher-logit RMSE](mnist-h1.png)

### Recursive majority · 4-layer teacher

![Recursive majority — First hidden activation h1 accuracy and teacher-logit RMSE](recursive-majority-h1.png)

</details>

## Supporting details

<details><summary>Methods, coverage and metric definitions</summary>

RAW uses the site directly. SAE reconstructs it. Output-aware SAE also penalizes teacher output error after reconstruction. TC predicts final teacher logits. JOINT and JOINT_logits both reconstruct the site. During dictionary training JOINT predicts teacher probabilities and JOINT_logits predicts logits. Every fresh G targets the original logits, the scores before softmax.

Development shortlists differ by method. Random had a smaller budget. DNF and MNIST each share one teacher, so repeated deterministic RAW linear fits are dependent. Dictionary and nonlinear student seeds vary. Recursive majority also varies the teacher. DNF reused dictionary SELECT for validation. RMSE is computed per replica as √(NMSE × summed FIT logit variance / output dimension), then averaged. Compare within a dataset and site.

Only the 10 extra cost-matched RAW configurations are omitted from the plots. They remain in the full table. Width alone cannot establish compression because input dimensions and encoder costs vary.

- DNF · Input x · RAW widths 504, 512
- DNF · First hidden activation h1 · RAW widths 510, 512
- MNIST · Input x · RAW widths 1344
- MNIST · First hidden activation h1 · RAW widths 1024
- Recursive majority · Input x · RAW widths 494, 547
- Recursive majority · First hidden activation h1 · RAW widths 510, 512

</details>

<details><summary>Smallest behavior-qualified G by parameter count across all tested architectures</summary>

### DNF · Input x

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | [256] | 17,154 | 100.000 ± 0.000 | 0.3396 ± 0.01248 |
| SAE | [32] | 16,482 | 99.875 ± 0.277 | 0.8977 ± 0.5006 |
| TC | [1] | 517 | 99.994 ± 0.004 | 2.794 ± 3.79 |
| JOINT | [16, 16] | 8,514 | 99.503 ± 0.098 | 3.928 ± 0.2757 |
| JOINT_logits | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.6702 ± 0.01663 |
| Output-aware SAE | [32] | 16,482 | 99.999 ± 0.002 | 0.7991 ± 0.04596 |
| Random | Unmet | — | — | — |

### DNF · First hidden activation h1

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 514 | 100.000 ± 0.000 | 1.019e-06 ± 0 |
| SAE | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.4503 ± 0.01225 |
| TC | [1] | 517 | 99.994 ± 0.005 | 1.282 ± 1.413 |
| JOINT | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.5705 ± 0.03938 |
| JOINT_logits | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.2518 ± 0.008569 |
| Output-aware SAE | [1] | 517 | 100.000 ± 0.000 | 2.356 ± 4.019 |
| Random | Unmet | — | — | — |

### MNIST · Input x

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | [128] | 101,770 | 97.582 ± 0.060 | 0.5494 ± 0.02077 |
| SAE | Unmet | — | — | — |
| TC | Unmet | — | — | — |
| JOINT | Unmet | — | — | — |
| JOINT_logits | Unmet | — | — | — |
| Output-aware SAE | [256] | 264,970 | 97.758 ± 0.061 | 0.7163 ± 0.01038 |
| Random | Unmet | — | — | — |

### MNIST · First hidden activation h1

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 2,570 | 97.860 ± 0.000 | 9.547e-07 ± 0 |
| SAE | Linear readout (no hidden layers) | 10,250 | 97.666 ± 0.072 | 0.5433 ± 0.0119 |
| TC | Unmet | — | — | — |
| JOINT | Linear readout (no hidden layers) | 10,250 | 97.648 ± 0.087 | 0.7864 ± 0.101 |
| JOINT_logits | Linear readout (no hidden layers) | 10,250 | 97.854 ± 0.037 | 0.2554 ± 0.007463 |
| Output-aware SAE | Linear readout (no hidden layers) | 10,250 | 97.830 ± 0.034 | 0.4548 ± 0.01098 |
| Random | Unmet | — | — | — |

### Recursive majority · Input x

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | [64, 16] | 2,866 | 99.646 ± 0.182 | 4.48 ± 0.7251 |
| SAE | [64, 16] | 33,906 | 99.981 ± 0.024 | 3.282 ± 0.5973 |
| TC | [1] | 517 | 99.994 ± 0.005 | 6.56 ± 1.719 |
| JOINT | [1] | 517 | 99.531 ± 0.070 | 7.572 ± 1.62 |
| JOINT_logits | [1] | 517 | 99.992 ± 0.007 | 6.92 ± 1.649 |
| Output-aware SAE | [64, 16] | 33,906 | 99.927 ± 0.069 | 3.741 ± 0.5637 |
| Random | Unmet | — | — | — |

### Recursive majority · First hidden activation h1

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | [16, 16] | 4,418 | 100.000 ± 0.001 | 1.955 ± 0.1625 |
| SAE | [8] | 4,122 | 99.530 ± 0.871 | 4.691 ± 1.483 |
| TC | Linear readout (no hidden layers) | 1,026 | 99.878 ± 0.048 | 4.384 ± 0.4707 |
| JOINT | [1] | 517 | 100.000 ± 0.000 | 6.53 ± 1.718 |
| JOINT_logits | [1] | 517 | 100.000 ± 0.000 | 6.085 ± 1.768 |
| Output-aware SAE | [8] | 4,122 | 99.578 ± 0.377 | 5.18 ± 1.644 |
| Random | Unmet | — | — | — |

</details>

<details><summary>All evaluated students · TEST means ± sample SD</summary>

### DNF · Input x

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 130 | 81.790 ± 0.000 | 8.818 ± 0 |
| RAW | [8] | 538 | 89.227 ± 1.359 | 5.756 ± 0.4355 |
| RAW | [16] | 1,074 | 96.965 ± 2.574 | 2.859 ± 1.403 |
| RAW | [16, 16] | 1,346 | 98.153 ± 1.890 | 2.537 ± 1.258 |
| RAW | [256] | 17,154 | 100.000 ± 0.000 | 0.3396 ± 0.01248 |
| RAW | [256, 256] | 82,946 | 100.000 ± 0.000 | 0.3127 ± 0.008313 |
| RAW | [504] | 33,770 | 100.000 ± 0.000 | 0.3183 ± 0.01528 |
| RAW | [512] | 34,306 | 100.000 ± 0.000 | 0.3117 ± 0.009044 |
| SAE | Linear readout (no hidden layers) | 1,026 | 82.081 ± 0.170 | 8.731 ± 0.01925 |
| SAE | [16, 16] | 8,514 | 95.785 ± 2.019 | 3.565 ± 0.9904 |
| SAE | [16, 64] | 9,426 | 96.259 ± 2.364 | 3.652 ± 0.8522 |
| SAE | [32] | 16,482 | 99.875 ± 0.277 | 0.8977 ± 0.5006 |
| SAE | [64, 64] | 37,122 | 99.998 ± 0.003 | 0.5744 ± 0.02156 |
| SAE | [256] | 131,842 | 99.998 ± 0.003 | 0.4969 ± 0.03478 |
| TC | Linear readout (no hidden layers) | 1,026 | 99.993 ± 0.004 | 0.9303 ± 0.02691 |
| TC | [1] | 517 | 99.994 ± 0.004 | 2.794 ± 3.79 |
| TC | [8] | 4,122 | 99.993 ± 0.004 | 0.9199 ± 0.03397 |
| TC | [16, 64] | 9,426 | 99.996 ± 0.002 | 0.7784 ± 0.02978 |
| TC | [64, 16] | 33,906 | 99.996 ± 0.004 | 0.7546 ± 0.03568 |
| TC | [256] | 131,842 | 99.999 ± 0.002 | 0.7465 ± 0.02359 |
| JOINT | Linear readout (no hidden layers) | 1,026 | 96.812 ± 0.280 | 5.794 ± 0.1162 |
| JOINT | [16] | 8,242 | 98.947 ± 0.149 | 4.129 ± 0.3014 |
| JOINT | [16, 16] | 8,514 | 99.503 ± 0.098 | 3.928 ± 0.2757 |
| JOINT | [64, 16] | 33,906 | 99.735 ± 0.207 | 2.166 ± 0.211 |
| JOINT | [64, 64] | 37,122 | 99.686 ± 0.176 | 1.859 ± 0.1406 |
| JOINT | [256] | 131,842 | 99.849 ± 0.058 | 2.142 ± 0.1912 |
| JOINT_logits | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.6702 ± 0.01663 |
| JOINT_logits | [1] | 517 | 95.874 ± 9.226 | 2.911 ± 4.952 |
| JOINT_logits | [8] | 4,122 | 100.000 ± 0.000 | 0.6824 ± 0.01841 |
| JOINT_logits | [16, 64] | 9,426 | 100.000 ± 0.000 | 0.6643 ± 0.01301 |
| JOINT_logits | [64, 16] | 33,906 | 99.999 ± 0.002 | 0.6192 ± 0.01462 |
| JOINT_logits | [256] | 131,842 | 100.000 ± 0.000 | 0.5536 ± 0.01099 |
| Output-aware SAE | Linear readout (no hidden layers) | 1,026 | 82.818 ± 0.410 | 8.231 ± 0.1558 |
| Output-aware SAE | [16, 16] | 8,514 | 89.615 ± 3.265 | 5.746 ± 0.8797 |
| Output-aware SAE | [16, 64] | 9,426 | 92.402 ± 3.523 | 4.854 ± 0.9895 |
| Output-aware SAE | [32] | 16,482 | 99.999 ± 0.002 | 0.7991 ± 0.04596 |
| Output-aware SAE | [64, 64] | 37,122 | 99.999 ± 0.002 | 0.7298 ± 0.01999 |
| Output-aware SAE | [256] | 131,842 | 99.999 ± 0.002 | 0.6137 ± 0.02337 |
| Random | Linear readout (no hidden layers) | 1,026 | 81.749 ± 0.123 | 9.017 ± 0.03335 |
| Random | [1] | 517 | 80.247 ± 1.207 | 9.439 ± 0.9464 |

### DNF · First hidden activation h1

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 514 | 100.000 ± 0.000 | 1.019e-06 ± 0 |
| RAW | [1] | 261 | 87.622 ± 11.300 | 7.133 ± 6.349 |
| RAW | [8] | 2,074 | 100.000 ± 0.000 | 0.09459 ± 0.1229 |
| RAW | [32] | 8,290 | 100.000 ± 0.000 | 0.01046 ± 0.002653 |
| RAW | [128] | 33,154 | 100.000 ± 0.000 | 0.007119 ± 0.0009654 |
| RAW | [256, 256] | 132,098 | 99.999 ± 0.002 | 0.02148 ± 0.002045 |
| RAW | [510] | 132,092 | 100.000 ± 0.000 | 0.01374 ± 0.001448 |
| RAW | [512] | 132,610 | 100.000 ± 0.000 | 0.01418 ± 0.001849 |
| SAE | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.4503 ± 0.01225 |
| SAE | [1] | 517 | 95.874 ± 9.226 | 2.9 ± 5.051 |
| SAE | [8] | 4,122 | 100.000 ± 0.000 | 0.4546 ± 0.01533 |
| SAE | [32] | 16,482 | 100.000 ± 0.000 | 0.4135 ± 0.01078 |
| SAE | [128] | 65,922 | 100.000 ± 0.000 | 0.3895 ± 0.008252 |
| SAE | [256, 256] | 197,634 | 99.995 ± 0.004 | 0.387 ± 0.0102 |
| TC | Linear readout (no hidden layers) | 1,026 | 99.995 ± 0.005 | 0.6216 ± 0.05428 |
| TC | [1] | 517 | 99.994 ± 0.005 | 1.282 ± 1.413 |
| TC | [8] | 4,122 | 99.995 ± 0.005 | 0.6172 ± 0.0566 |
| TC | [32] | 16,482 | 99.996 ± 0.005 | 0.6066 ± 0.05594 |
| TC | [128] | 65,922 | 99.995 ± 0.005 | 0.5944 ± 0.04289 |
| TC | [256, 256] | 197,634 | 99.994 ± 0.005 | 0.5934 ± 0.04696 |
| JOINT | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.5705 ± 0.03938 |
| JOINT | [1] | 517 | 95.865 ± 9.221 | 2.978 ± 4.914 |
| JOINT | [8] | 4,122 | 99.998 ± 0.003 | 0.5516 ± 0.04542 |
| JOINT | [32] | 16,482 | 100.000 ± 0.000 | 0.5276 ± 0.04279 |
| JOINT | [128] | 65,922 | 100.000 ± 0.000 | 0.4256 ± 0.02739 |
| JOINT | [256, 256] | 197,634 | 100.000 ± 0.000 | 0.4147 ± 0.0235 |
| JOINT_logits | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.2518 ± 0.008569 |
| JOINT_logits | [1] | 517 | 95.874 ± 9.226 | 2.591 ± 5.131 |
| JOINT_logits | [8] | 4,122 | 100.000 ± 0.000 | 0.2697 ± 0.01775 |
| JOINT_logits | [32] | 16,482 | 100.000 ± 0.000 | 0.2636 ± 0.006586 |
| JOINT_logits | [128] | 65,922 | 100.000 ± 0.000 | 0.2506 ± 0.01077 |
| JOINT_logits | [256, 256] | 197,634 | 100.000 ± 0.000 | 0.253 ± 0.007897 |
| Output-aware SAE | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 0.2975 ± 0.008772 |
| Output-aware SAE | [1] | 517 | 100.000 ± 0.000 | 2.356 ± 4.019 |
| Output-aware SAE | [8] | 4,122 | 100.000 ± 0.000 | 0.3467 ± 0.09021 |
| Output-aware SAE | [32] | 16,482 | 100.000 ± 0.000 | 0.295 ± 0.008181 |
| Output-aware SAE | [128] | 65,922 | 100.000 ± 0.000 | 0.2808 ± 0.008289 |
| Output-aware SAE | [256, 256] | 197,634 | 100.000 ± 0.000 | 0.2846 ± 0.008091 |
| Random | Linear readout (no hidden layers) | 1,026 | 99.082 ± 0.131 | 2.479 ± 0.07432 |
| Random | [1] | 517 | 95.131 ± 8.812 | 4.323 ± 4.163 |

### MNIST · Input x

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 7,850 | 86.490 ± 0.000 | 2.949 ± 0 |
| RAW | [1] | 805 | 16.834 ± 6.477 | 7.08 ± 0.5926 |
| RAW | [64, 16] | 51,450 | 96.922 ± 0.357 | 0.9645 ± 0.1212 |
| RAW | [64, 64] | 55,050 | 97.256 ± 0.113 | 0.8105 ± 0.05243 |
| RAW | [128] | 101,770 | 97.582 ± 0.060 | 0.5494 ± 0.02077 |
| RAW | [256] | 203,530 | 97.744 ± 0.047 | 0.3272 ± 0.009837 |
| RAW | [1344] | 1,068,490 | 97.854 ± 0.034 | 0.201 ± 0.01686 |
| SAE | Linear readout (no hidden layers) | 10,250 | 87.532 ± 0.281 | 2.985 ± 0.006253 |
| SAE | [1] | 1,045 | 19.296 ± 5.343 | 6.863 ± 0.4831 |
| SAE | [64, 64] | 70,410 | 97.208 ± 0.109 | 1.081 ± 0.01719 |
| SAE | [128] | 132,490 | 97.498 ± 0.097 | 0.9665 ± 0.02114 |
| SAE | [256] | 264,970 | 97.694 ± 0.106 | 0.8367 ± 0.003471 |
| SAE | [256, 256] | 330,762 | 97.768 ± 0.086 | 0.8071 ± 0.006458 |
| TC | Linear readout (no hidden layers) | 10,250 | 97.586 ± 0.061 | 0.7021 ± 0.01545 |
| TC | [1] | 1,045 | 22.472 ± 0.143 | 6.552 ± 0.004168 |
| TC | [4] | 4,150 | 75.462 ± 3.039 | 3.994 ± 0.09536 |
| TC | [64, 64] | 70,410 | 97.562 ± 0.053 | 0.7322 ± 0.01814 |
| TC | [128] | 132,490 | 97.618 ± 0.049 | 0.7223 ± 0.02858 |
| TC | [256] | 264,970 | 97.632 ± 0.028 | 0.704 ± 0.03211 |
| JOINT | Linear readout (no hidden layers) | 10,250 | 96.082 ± 0.120 | 2.227 ± 0.00779 |
| JOINT | [1] | 1,045 | 19.836 ± 5.648 | 6.833 ± 0.5007 |
| JOINT | [64, 64] | 70,410 | 97.472 ± 0.106 | 1.244 ± 0.01332 |
| JOINT | [128] | 132,490 | 97.622 ± 0.090 | 1.14 ± 0.02029 |
| JOINT | [256] | 264,970 | 97.758 ± 0.098 | 1.043 ± 0.0156 |
| JOINT | [256, 256] | 330,762 | 97.734 ± 0.057 | 1.033 ± 0.01424 |
| JOINT_logits | Linear readout (no hidden layers) | 10,250 | 96.844 ± 0.068 | 1.156 ± 0.006587 |
| JOINT_logits | [1] | 1,045 | 22.456 ± 0.179 | 6.561 ± 0.004357 |
| JOINT_logits | [64, 64] | 70,410 | 97.370 ± 0.128 | 0.9174 ± 0.01444 |
| JOINT_logits | [128] | 132,490 | 97.564 ± 0.080 | 0.8117 ± 0.0149 |
| JOINT_logits | [256] | 264,970 | 97.668 ± 0.091 | 0.7183 ± 0.0099 |
| JOINT_logits | [256, 256] | 330,762 | 97.746 ± 0.071 | 0.7056 ± 0.01372 |
| Output-aware SAE | Linear readout (no hidden layers) | 10,250 | 87.930 ± 0.243 | 2.895 ± 0.0198 |
| Output-aware SAE | [1] | 1,045 | 19.262 ± 5.323 | 6.858 ± 0.486 |
| Output-aware SAE | [4] | 4,150 | 54.314 ± 23.568 | 4.938 ± 1.17 |
| Output-aware SAE | [64, 64] | 70,410 | 97.286 ± 0.117 | 0.9792 ± 0.02188 |
| Output-aware SAE | [128] | 132,490 | 97.554 ± 0.102 | 0.837 ± 0.008934 |
| Output-aware SAE | [256] | 264,970 | 97.758 ± 0.061 | 0.7163 ± 0.01038 |
| Random | Linear readout (no hidden layers) | 10,250 | 91.330 ± 0.207 | 2.649 ± 0.0251 |
| Random | [256] | 264,970 | 95.828 ± 0.241 | 1.861 ± 0.009299 |

### MNIST · First hidden activation h1

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 2,570 | 97.860 ± 0.000 | 9.547e-07 ± 0 |
| RAW | [1] | 277 | 19.956 ± 5.711 | 6.779 ± 0.5303 |
| RAW | [4, 4] | 1,098 | 56.036 ± 8.943 | 4.771 ± 0.3938 |
| RAW | [8] | 2,146 | 94.074 ± 4.544 | 2.069 ± 0.5697 |
| RAW | [64, 16] | 17,658 | 97.866 ± 0.009 | 0.02451 ± 0.002777 |
| RAW | [256, 256] | 134,154 | 97.874 ± 0.005 | 0.03518 ± 0.004636 |
| RAW | [1024] | 273,418 | 97.886 ± 0.018 | 0.05784 ± 0.003123 |
| SAE | Linear readout (no hidden layers) | 10,250 | 97.666 ± 0.072 | 0.5433 ± 0.0119 |
| SAE | [1] | 1,045 | 22.448 ± 0.149 | 6.55 ± 0.004322 |
| SAE | [4, 4] | 4,170 | 54.656 ± 31.929 | 5.021 ± 1.879 |
| SAE | [8] | 8,290 | 92.698 ± 6.803 | 2.327 ± 0.7224 |
| SAE | [64] | 66,250 | 97.682 ± 0.046 | 0.5292 ± 0.009124 |
| SAE | [256, 256] | 330,762 | 97.710 ± 0.055 | 0.4874 ± 0.01162 |
| TC | Linear readout (no hidden layers) | 10,250 | 97.520 ± 0.234 | 0.6825 ± 0.2265 |
| TC | [1] | 1,045 | 12.132 ± 5.349 | 7.505 ± 0.4983 |
| TC | [4, 4] | 4,170 | 12.274 ± 5.467 | 7.574 ± 0.5845 |
| TC | [8] | 8,290 | 42.560 ± 34.539 | 5.683 ± 2.093 |
| TC | [64] | 66,250 | 58.450 ± 43.577 | 4.544 ± 2.861 |
| TC | [256, 256] | 330,762 | 62.212 ± 43.768 | 4.09 ± 3.044 |
| JOINT | Linear readout (no hidden layers) | 10,250 | 97.648 ± 0.087 | 0.7864 ± 0.101 |
| JOINT | [1] | 1,045 | 22.494 ± 0.208 | 6.553 ± 0.005758 |
| JOINT | [8] | 8,290 | 93.748 ± 5.662 | 2.343 ± 0.6593 |
| JOINT | [16, 64] | 18,138 | 97.664 ± 0.045 | 0.8151 ± 0.1508 |
| JOINT | [32] | 33,130 | 97.712 ± 0.040 | 0.7523 ± 0.08434 |
| JOINT | [256, 256] | 330,762 | 97.810 ± 0.023 | 0.5018 ± 0.03907 |
| JOINT_logits | Linear readout (no hidden layers) | 10,250 | 97.854 ± 0.037 | 0.2554 ± 0.007463 |
| JOINT_logits | [1] | 1,045 | 22.478 ± 0.154 | 6.549 ± 0.004427 |
| JOINT_logits | [4, 4] | 4,170 | 44.578 ± 32.817 | 5.873 ± 2.1 |
| JOINT_logits | [8] | 8,290 | 93.506 ± 7.144 | 2.103 ± 0.7711 |
| JOINT_logits | [64] | 66,250 | 97.860 ± 0.052 | 0.2578 ± 0.007675 |
| JOINT_logits | [256, 256] | 330,762 | 97.852 ± 0.058 | 0.2584 ± 0.008124 |
| Output-aware SAE | Linear readout (no hidden layers) | 10,250 | 97.830 ± 0.034 | 0.4548 ± 0.01098 |
| Output-aware SAE | [1] | 1,045 | 22.460 ± 0.161 | 6.55 ± 0.004611 |
| Output-aware SAE | [4, 4] | 4,170 | 68.490 ± 13.914 | 4.278 ± 0.5836 |
| Output-aware SAE | [8] | 8,290 | 94.224 ± 4.712 | 1.993 ± 0.6113 |
| Output-aware SAE | [64] | 66,250 | 97.822 ± 0.019 | 0.4511 ± 0.009802 |
| Output-aware SAE | [256, 256] | 330,762 | 97.794 ± 0.043 | 0.426 ± 0.009498 |
| Random | Linear readout (no hidden layers) | 10,250 | 95.718 ± 0.191 | 1.706 ± 0.03085 |

### Recursive majority · Input x

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 56 | 80.578 ± 0.000 | 15.57 ± 1.288 |
| RAW | [64] | 1,922 | 96.213 ± 1.676 | 7.916 ± 1.155 |
| RAW | [64, 16] | 2,866 | 99.646 ± 0.182 | 4.48 ± 0.7251 |
| RAW | [64, 64, 64] | 10,242 | 99.998 ± 0.003 | 2.196 ± 0.4023 |
| RAW | [256] | 7,682 | 99.898 ± 0.024 | 4.733 ± 0.4193 |
| RAW | [256, 256, 256] | 139,266 | 100.000 ± 0.000 | 1.388 ± 0.2203 |
| RAW | [494] | 14,822 | 99.989 ± 0.009 | 4.048 ± 0.347 |
| RAW | [547] | 16,412 | 99.996 ± 0.002 | 3.904 ± 0.288 |
| SAE | Linear readout (no hidden layers) | 1,026 | 80.540 ± 0.053 | 15.48 ± 1.283 |
| SAE | [16, 16, 16] | 8,786 | 95.217 ± 1.965 | 8.085 ± 1.679 |
| SAE | [16, 64] | 9,426 | 96.582 ± 2.922 | 6.513 ± 1.413 |
| SAE | [64, 16] | 33,906 | 99.981 ± 0.024 | 3.282 ± 0.5973 |
| SAE | [64, 64] | 37,122 | 99.999 ± 0.002 | 2.548 ± 0.3221 |
| SAE | [256, 256, 256] | 263,426 | 100.000 ± 0.000 | 1.466 ± 0.1952 |
| TC | Linear readout (no hidden layers) | 1,026 | 99.995 ± 0.004 | 3.042 ± 0.301 |
| TC | [1] | 517 | 99.994 ± 0.005 | 6.56 ± 1.719 |
| TC | [2] | 1,032 | 99.994 ± 0.005 | 5.121 ± 1.55 |
| TC | [4] | 2,062 | 99.997 ± 0.005 | 2.417 ± 0.6698 |
| TC | [32] | 16,482 | 100.000 ± 0.001 | 1.838 ± 0.2112 |
| TC | [256, 256, 256] | 263,426 | 100.000 ± 0.001 | 1.471 ± 0.2126 |
| JOINT | Linear readout (no hidden layers) | 1,026 | 99.468 ± 0.055 | 5.14 ± 0.5195 |
| JOINT | [1] | 517 | 99.531 ± 0.070 | 7.572 ± 1.62 |
| JOINT | [16, 16, 16] | 8,786 | 99.928 ± 0.017 | 2.555 ± 0.3695 |
| JOINT | [16, 64] | 9,426 | 99.919 ± 0.035 | 2.488 ± 0.3625 |
| JOINT | [64, 64, 64] | 41,282 | 99.977 ± 0.006 | 1.854 ± 0.2392 |
| JOINT | [256, 256, 256] | 263,426 | 99.994 ± 0.004 | 1.643 ± 0.2286 |
| JOINT_logits | Linear readout (no hidden layers) | 1,026 | 99.990 ± 0.009 | 3.898 ± 0.3412 |
| JOINT_logits | [1] | 517 | 99.992 ± 0.007 | 6.92 ± 1.649 |
| JOINT_logits | [4] | 2,062 | 99.992 ± 0.013 | 2.703 ± 0.8869 |
| JOINT_logits | [4, 4] | 2,082 | 99.996 ± 0.007 | 2.299 ± 0.2673 |
| JOINT_logits | [64] | 32,962 | 100.000 ± 0.000 | 1.919 ± 0.2294 |
| JOINT_logits | [256, 256, 256] | 263,426 | 99.997 ± 0.002 | 1.497 ± 0.2068 |
| Output-aware SAE | Linear readout (no hidden layers) | 1,026 | 80.623 ± 0.031 | 15.51 ± 1.274 |
| Output-aware SAE | [64] | 32,962 | 99.267 ± 0.257 | 5.612 ± 0.5735 |
| Output-aware SAE | [64, 16] | 33,906 | 99.927 ± 0.069 | 3.741 ± 0.5637 |
| Output-aware SAE | [64, 64] | 37,122 | 99.994 ± 0.004 | 2.998 ± 0.2458 |
| Output-aware SAE | [64, 64, 64] | 41,282 | 100.000 ± 0.001 | 1.882 ± 0.2571 |
| Output-aware SAE | [256, 256, 256] | 263,426 | 100.000 ± 0.001 | 1.509 ± 0.2753 |
| Random | Linear readout (no hidden layers) | 1,026 | 79.278 ± 0.192 | 16.16 ± 1.342 |
| Random | [1] | 517 | 79.187 ± 0.186 | 16.67 ± 1.546 |
| Random | [4] | 2,062 | 80.936 ± 0.381 | 15.25 ± 1.184 |

### Recursive majority · First hidden activation h1

| Feature method | Hidden widths | G parameters | TEST accuracy (%) | TEST RMSE |
|---|---|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 514 | 92.459 ± 0.831 | 9.229 ± 0.7853 |
| RAW | [4, 4] | 1,058 | 86.418 ± 20.426 | 10.89 ± 9.318 |
| RAW | [8] | 2,074 | 97.362 ± 3.491 | 6.012 ± 2.599 |
| RAW | [16] | 4,146 | 99.353 ± 1.354 | 4.113 ± 1.651 |
| RAW | [16, 16] | 4,418 | 100.000 ± 0.001 | 1.955 ± 0.1625 |
| RAW | [256, 256] | 132,098 | 100.000 ± 0.000 | 0.4564 ± 0.06163 |
| RAW | [510] | 132,092 | 100.000 ± 0.000 | 0.7669 ± 0.0804 |
| RAW | [512] | 132,610 | 100.000 ± 0.000 | 0.7665 ± 0.08294 |
| SAE | Linear readout (no hidden layers) | 1,026 | 91.948 ± 0.654 | 9.427 ± 0.6434 |
| SAE | [4, 4] | 2,082 | 95.880 ± 1.259 | 7.177 ± 1.269 |
| SAE | [8] | 4,122 | 99.530 ± 0.871 | 4.691 ± 1.483 |
| SAE | [16, 16] | 8,514 | 99.880 ± 0.239 | 3.003 ± 1.068 |
| SAE | [16, 64] | 9,426 | 99.997 ± 0.005 | 1.93 ± 0.2031 |
| SAE | [256, 256] | 197,634 | 100.000 ± 0.000 | 1.264 ± 0.1101 |
| TC | Linear readout (no hidden layers) | 1,026 | 99.878 ± 0.048 | 4.384 ± 0.4707 |
| TC | [1] | 517 | 89.889 ± 22.288 | 10.85 ± 7.264 |
| TC | [16] | 8,242 | 99.881 ± 0.036 | 3.045 ± 0.4429 |
| TC | [16, 16] | 8,514 | 99.850 ± 0.045 | 2.909 ± 0.3608 |
| TC | [64, 64] | 37,122 | 99.844 ± 0.051 | 2.496 ± 0.3593 |
| TC | [256, 256] | 197,634 | 99.908 ± 0.032 | 2.519 ± 0.3525 |
| JOINT | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 2.936 ± 0.4543 |
| JOINT | [1] | 517 | 100.000 ± 0.000 | 6.53 ± 1.718 |
| JOINT | [2] | 1,032 | 100.000 ± 0.000 | 5.936 ± 1.197 |
| JOINT | [4] | 2,062 | 100.000 ± 0.001 | 3.481 ± 2.759 |
| JOINT | [32] | 16,482 | 100.000 ± 0.000 | 1.629 ± 0.2013 |
| JOINT | [256, 256] | 197,634 | 100.000 ± 0.000 | 1.272 ± 0.1573 |
| JOINT_logits | Linear readout (no hidden layers) | 1,026 | 100.000 ± 0.000 | 1.415 ± 0.1554 |
| JOINT_logits | [1] | 517 | 100.000 ± 0.000 | 6.085 ± 1.768 |
| JOINT_logits | [8] | 4,122 | 100.000 ± 0.000 | 1.308 ± 0.1725 |
| JOINT_logits | [32] | 16,482 | 100.000 ± 0.000 | 1.239 ± 0.1394 |
| JOINT_logits | [128] | 65,922 | 100.000 ± 0.000 | 1.139 ± 0.1363 |
| JOINT_logits | [256, 256] | 197,634 | 100.000 ± 0.000 | 1.043 ± 0.1164 |
| Output-aware SAE | Linear readout (no hidden layers) | 1,026 | 92.417 ± 0.766 | 9.165 ± 0.7724 |
| Output-aware SAE | [8] | 4,122 | 99.578 ± 0.377 | 5.18 ± 1.644 |
| Output-aware SAE | [16] | 8,242 | 99.882 ± 0.214 | 3.589 ± 1.012 |
| Output-aware SAE | [16, 16] | 8,514 | 99.860 ± 0.283 | 2.928 ± 1.138 |
| Output-aware SAE | [16, 64] | 9,426 | 99.996 ± 0.004 | 1.924 ± 0.217 |
| Output-aware SAE | [256, 256] | 197,634 | 100.000 ± 0.000 | 1.191 ± 0.1638 |
| Random | Linear readout (no hidden layers) | 1,026 | 88.093 ± 0.895 | 11.72 ± 0.6311 |
| Random | [1] | 517 | 88.163 ± 0.932 | 12.47 ± 1.091 |

</details>

<details><summary>Dictionary checks · accuracy (%) / logit RMSE</summary>

The existing output decoder reads the frozen code. Probability predictions have no logit RMSE. The original teacher remainder applies the suffix to the original site, including the whole teacher at x. Reconstruction decodes the activation before applying that suffix. N/A marks unavailable measurements.

### DNF · Input x

Original teacher remainder · 100.000 ± 0.000 / 0 ± 0

| Feature method | Existing output decoder | Reconstruction + teacher remainder |
|---|---|---|
| RAW | N/A | N/A |
| SAE | N/A | 100.000 ± 0.000 / 0.2118 ± 0.02608 |
| TC | 99.968 ± 0.023 / 1.367 ± 0.04106 | N/A |
| JOINT | 98.335 ± 0.089 / N/A | 99.136 ± 0.340 / 2.693 ± 0.3974 |
| JOINT_logits | 100.000 ± 0.000 / 0.6999 ± 0.01459 | 99.669 ± 0.097 / 2.35 ± 0.2134 |
| Output-aware SAE | N/A | 99.999 ± 0.002 / 0.3748 ± 0.04868 |
| Random | N/A | N/A |

### DNF · First hidden activation h1

Original teacher remainder · 100.000 ± 0.000 / 0 ± 0

| Feature method | Existing output decoder | Reconstruction + teacher remainder |
|---|---|---|
| RAW | N/A | N/A |
| SAE | N/A | 100.000 ± 0.000 / 0.4997 ± 0.01066 |
| TC | 99.994 ± 0.007 / 0.935 ± 0.04714 | N/A |
| JOINT | 100.000 ± 0.000 / N/A | 100.000 ± 0.000 / 0.6504 ± 0.08954 |
| JOINT_logits | 100.000 ± 0.000 / 0.2579 ± 0.00841 | 100.000 ± 0.000 / 0.3013 ± 0.006708 |
| Output-aware SAE | N/A | 100.000 ± 0.000 / 0.3091 ± 0.009451 |
| Random | N/A | N/A |

### MNIST · Input x

Original teacher remainder · 97.860 ± 0.000 / 0 ± 0

| Feature method | Existing output decoder | Reconstruction + teacher remainder |
|---|---|---|
| RAW | N/A | N/A |
| SAE | N/A | 97.860 ± 0.091 / 0.7957 ± 0.008523 |
| TC | 97.558 ± 0.072 / 0.7687 ± 0.0482 | N/A |
| JOINT | 96.670 ± 0.062 / N/A | 97.874 ± 0.038 / 1.006 ± 0.0223 |
| JOINT_logits | 96.768 ± 0.083 / 1.2 ± 0.006626 | 97.800 ± 0.042 / 0.791 ± 0.01541 |
| Output-aware SAE | N/A | 97.912 ± 0.038 / 0.5892 ± 0.01043 |
| Random | N/A | N/A |

### MNIST · First hidden activation h1

Original teacher remainder · 97.860 ± 0.000 / 0 ± 0

| Feature method | Existing output decoder | Reconstruction + teacher remainder |
|---|---|---|
| RAW | N/A | N/A |
| SAE | N/A | 97.674 ± 0.063 / 0.5662 ± 0.01341 |
| TC | 79.310 ± 14.561 / 5.499 ± 2.661 | N/A |
| JOINT | 98.080 ± 0.059 / N/A | 97.668 ± 0.067 / 0.8118 ± 0.1004 |
| JOINT_logits | 97.852 ± 0.049 / 0.2919 ± 0.006047 | 97.818 ± 0.061 / 0.3456 ± 0.008224 |
| Output-aware SAE | N/A | 97.794 ± 0.034 / 0.4824 ± 0.00946 |
| Random | N/A | N/A |

### Recursive majority · Input x

Original teacher remainder · 100.000 ± 0.000 / 0 ± 0

| Feature method | Existing output decoder | Reconstruction + teacher remainder |
|---|---|---|
| RAW | N/A | N/A |
| SAE | N/A | 100.000 ± 0.000 / 0.279 ± 0.01781 |
| TC | 99.989 ± 0.005 / 3.217 ± 0.3111 | N/A |
| JOINT | 99.198 ± 0.079 / N/A | 96.293 ± 0.259 / 9.235 ± 1.251 |
| JOINT_logits | 99.959 ± 0.023 / 4.294 ± 0.3202 | 98.391 ± 0.167 / 7.136 ± 0.8508 |
| Output-aware SAE | N/A | 100.000 ± 0.000 / 0.2283 ± 0.03661 |
| Random | N/A | N/A |

### Recursive majority · First hidden activation h1

Original teacher remainder · 100.000 ± 0.000 / 0 ± 0

| Feature method | Existing output decoder | Reconstruction + teacher remainder |
|---|---|---|
| RAW | N/A | N/A |
| SAE | N/A | 100.000 ± 0.000 / 1.388 ± 0.1653 |
| TC | 99.769 ± 0.101 / 5.524 ± 0.5997 | N/A |
| JOINT | 100.000 ± 0.000 / N/A | 100.000 ± 0.001 / 2.097 ± 0.2346 |
| JOINT_logits | 100.000 ± 0.000 / 1.448 ± 0.155 | 100.000 ± 0.000 / 1.772 ± 0.2405 |
| Output-aware SAE | N/A | 100.000 ± 0.000 / 1.019 ± 0.1162 |
| Random | N/A | N/A |

</details>

<details><summary>Efficiency · dense multiply-accumulates per example</summary>

### DNF · Input x

| Feature method | Widths | Prefix MACs | Encoder MACs | G MACs | Total MACs |
|---|---|---:|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 0 | 0 | 128 | 128 |
| RAW | [8] | 0 | 0 | 528 | 528 |
| RAW | [16] | 0 | 0 | 1056 | 1056 |
| RAW | [16, 16] | 0 | 0 | 1312 | 1312 |
| RAW | [256] | 0 | 0 | 16896 | 16896 |
| RAW | [256, 256] | 0 | 0 | 82432 | 82432 |
| RAW | [504] | 0 | 0 | 33264 | 33264 |
| RAW | [512] | 0 | 0 | 33792 | 33792 |
| SAE | Linear readout (no hidden layers) | 0 | 32768 | 1024 | 33792 |
| SAE | [16, 16] | 0 | 32768 | 8480 | 41248 |
| SAE | [16, 64] | 0 | 32768 | 9344 | 42112 |
| SAE | [32] | 0 | 32768 | 16448 | 49216 |
| SAE | [64, 64] | 0 | 32768 | 36992 | 69760 |
| SAE | [256] | 0 | 32768 | 131584 | 164352 |
| TC | Linear readout (no hidden layers) | 0 | 32768 | 1024 | 33792 |
| TC | [1] | 0 | 32768 | 514 | 33282 |
| TC | [8] | 0 | 32768 | 4112 | 36880 |
| TC | [16, 64] | 0 | 32768 | 9344 | 42112 |
| TC | [64, 16] | 0 | 32768 | 33824 | 66592 |
| TC | [256] | 0 | 32768 | 131584 | 164352 |
| JOINT | Linear readout (no hidden layers) | 0 | 32768 | 1024 | 33792 |
| JOINT | [16] | 0 | 32768 | 8224 | 40992 |
| JOINT | [16, 16] | 0 | 32768 | 8480 | 41248 |
| JOINT | [64, 16] | 0 | 32768 | 33824 | 66592 |
| JOINT | [64, 64] | 0 | 32768 | 36992 | 69760 |
| JOINT | [256] | 0 | 32768 | 131584 | 164352 |
| JOINT_logits | Linear readout (no hidden layers) | 0 | 32768 | 1024 | 33792 |
| JOINT_logits | [1] | 0 | 32768 | 514 | 33282 |
| JOINT_logits | [8] | 0 | 32768 | 4112 | 36880 |
| JOINT_logits | [16, 64] | 0 | 32768 | 9344 | 42112 |
| JOINT_logits | [64, 16] | 0 | 32768 | 33824 | 66592 |
| JOINT_logits | [256] | 0 | 32768 | 131584 | 164352 |
| Output-aware SAE | Linear readout (no hidden layers) | 0 | 32768 | 1024 | 33792 |
| Output-aware SAE | [16, 16] | 0 | 32768 | 8480 | 41248 |
| Output-aware SAE | [16, 64] | 0 | 32768 | 9344 | 42112 |
| Output-aware SAE | [32] | 0 | 32768 | 16448 | 49216 |
| Output-aware SAE | [64, 64] | 0 | 32768 | 36992 | 69760 |
| Output-aware SAE | [256] | 0 | 32768 | 131584 | 164352 |
| Random | Linear readout (no hidden layers) | 0 | 32768 | 1024 | 33792 |
| Random | [1] | 0 | 32768 | 514 | 33282 |

### DNF · First hidden activation h1

| Feature method | Widths | Prefix MACs | Encoder MACs | G MACs | Total MACs |
|---|---|---:|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 16384 | 0 | 512 | 16896 |
| RAW | [1] | 16384 | 0 | 258 | 16642 |
| RAW | [8] | 16384 | 0 | 2064 | 18448 |
| RAW | [32] | 16384 | 0 | 8256 | 24640 |
| RAW | [128] | 16384 | 0 | 33024 | 49408 |
| RAW | [256, 256] | 16384 | 0 | 131584 | 147968 |
| RAW | [510] | 16384 | 0 | 131580 | 147964 |
| RAW | [512] | 16384 | 0 | 132096 | 148480 |
| SAE | Linear readout (no hidden layers) | 16384 | 131072 | 1024 | 148480 |
| SAE | [1] | 16384 | 131072 | 514 | 147970 |
| SAE | [8] | 16384 | 131072 | 4112 | 151568 |
| SAE | [32] | 16384 | 131072 | 16448 | 163904 |
| SAE | [128] | 16384 | 131072 | 65792 | 213248 |
| SAE | [256, 256] | 16384 | 131072 | 197120 | 344576 |
| TC | Linear readout (no hidden layers) | 16384 | 131072 | 1024 | 148480 |
| TC | [1] | 16384 | 131072 | 514 | 147970 |
| TC | [8] | 16384 | 131072 | 4112 | 151568 |
| TC | [32] | 16384 | 131072 | 16448 | 163904 |
| TC | [128] | 16384 | 131072 | 65792 | 213248 |
| TC | [256, 256] | 16384 | 131072 | 197120 | 344576 |
| JOINT | Linear readout (no hidden layers) | 16384 | 131072 | 1024 | 148480 |
| JOINT | [1] | 16384 | 131072 | 514 | 147970 |
| JOINT | [8] | 16384 | 131072 | 4112 | 151568 |
| JOINT | [32] | 16384 | 131072 | 16448 | 163904 |
| JOINT | [128] | 16384 | 131072 | 65792 | 213248 |
| JOINT | [256, 256] | 16384 | 131072 | 197120 | 344576 |
| JOINT_logits | Linear readout (no hidden layers) | 16384 | 131072 | 1024 | 148480 |
| JOINT_logits | [1] | 16384 | 131072 | 514 | 147970 |
| JOINT_logits | [8] | 16384 | 131072 | 4112 | 151568 |
| JOINT_logits | [32] | 16384 | 131072 | 16448 | 163904 |
| JOINT_logits | [128] | 16384 | 131072 | 65792 | 213248 |
| JOINT_logits | [256, 256] | 16384 | 131072 | 197120 | 344576 |
| Output-aware SAE | Linear readout (no hidden layers) | 16384 | 131072 | 1024 | 148480 |
| Output-aware SAE | [1] | 16384 | 131072 | 514 | 147970 |
| Output-aware SAE | [8] | 16384 | 131072 | 4112 | 151568 |
| Output-aware SAE | [32] | 16384 | 131072 | 16448 | 163904 |
| Output-aware SAE | [128] | 16384 | 131072 | 65792 | 213248 |
| Output-aware SAE | [256, 256] | 16384 | 131072 | 197120 | 344576 |
| Random | Linear readout (no hidden layers) | 16384 | 131072 | 1024 | 148480 |
| Random | [1] | 16384 | 131072 | 514 | 147970 |

### MNIST · Input x

| Feature method | Widths | Prefix MACs | Encoder MACs | G MACs | Total MACs |
|---|---|---:|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 0 | 0 | 7840 | 7840 |
| RAW | [1] | 0 | 0 | 794 | 794 |
| RAW | [64, 16] | 0 | 0 | 51360 | 51360 |
| RAW | [64, 64] | 0 | 0 | 54912 | 54912 |
| RAW | [128] | 0 | 0 | 101632 | 101632 |
| RAW | [256] | 0 | 0 | 203264 | 203264 |
| RAW | [1344] | 0 | 0 | 1067136 | 1067136 |
| SAE | Linear readout (no hidden layers) | 0 | 802816 | 10240 | 813056 |
| SAE | [1] | 0 | 802816 | 1034 | 803850 |
| SAE | [64, 64] | 0 | 802816 | 70272 | 873088 |
| SAE | [128] | 0 | 802816 | 132352 | 935168 |
| SAE | [256] | 0 | 802816 | 264704 | 1067520 |
| SAE | [256, 256] | 0 | 802816 | 330240 | 1133056 |
| TC | Linear readout (no hidden layers) | 0 | 802816 | 10240 | 813056 |
| TC | [1] | 0 | 802816 | 1034 | 803850 |
| TC | [4] | 0 | 802816 | 4136 | 806952 |
| TC | [64, 64] | 0 | 802816 | 70272 | 873088 |
| TC | [128] | 0 | 802816 | 132352 | 935168 |
| TC | [256] | 0 | 802816 | 264704 | 1067520 |
| JOINT | Linear readout (no hidden layers) | 0 | 802816 | 10240 | 813056 |
| JOINT | [1] | 0 | 802816 | 1034 | 803850 |
| JOINT | [64, 64] | 0 | 802816 | 70272 | 873088 |
| JOINT | [128] | 0 | 802816 | 132352 | 935168 |
| JOINT | [256] | 0 | 802816 | 264704 | 1067520 |
| JOINT | [256, 256] | 0 | 802816 | 330240 | 1133056 |
| JOINT_logits | Linear readout (no hidden layers) | 0 | 802816 | 10240 | 813056 |
| JOINT_logits | [1] | 0 | 802816 | 1034 | 803850 |
| JOINT_logits | [64, 64] | 0 | 802816 | 70272 | 873088 |
| JOINT_logits | [128] | 0 | 802816 | 132352 | 935168 |
| JOINT_logits | [256] | 0 | 802816 | 264704 | 1067520 |
| JOINT_logits | [256, 256] | 0 | 802816 | 330240 | 1133056 |
| Output-aware SAE | Linear readout (no hidden layers) | 0 | 802816 | 10240 | 813056 |
| Output-aware SAE | [1] | 0 | 802816 | 1034 | 803850 |
| Output-aware SAE | [4] | 0 | 802816 | 4136 | 806952 |
| Output-aware SAE | [64, 64] | 0 | 802816 | 70272 | 873088 |
| Output-aware SAE | [128] | 0 | 802816 | 132352 | 935168 |
| Output-aware SAE | [256] | 0 | 802816 | 264704 | 1067520 |
| Random | Linear readout (no hidden layers) | 0 | 802816 | 10240 | 813056 |
| Random | [256] | 0 | 802816 | 264704 | 1067520 |

### MNIST · First hidden activation h1

| Feature method | Widths | Prefix MACs | Encoder MACs | G MACs | Total MACs |
|---|---|---:|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 200704 | 0 | 2560 | 203264 |
| RAW | [1] | 200704 | 0 | 266 | 200970 |
| RAW | [4, 4] | 200704 | 0 | 1080 | 201784 |
| RAW | [8] | 200704 | 0 | 2128 | 202832 |
| RAW | [64, 16] | 200704 | 0 | 17568 | 218272 |
| RAW | [256, 256] | 200704 | 0 | 133632 | 334336 |
| RAW | [1024] | 200704 | 0 | 272384 | 473088 |
| SAE | Linear readout (no hidden layers) | 200704 | 262144 | 10240 | 473088 |
| SAE | [1] | 200704 | 262144 | 1034 | 463882 |
| SAE | [4, 4] | 200704 | 262144 | 4152 | 467000 |
| SAE | [8] | 200704 | 262144 | 8272 | 471120 |
| SAE | [64] | 200704 | 262144 | 66176 | 529024 |
| SAE | [256, 256] | 200704 | 262144 | 330240 | 793088 |
| TC | Linear readout (no hidden layers) | 200704 | 262144 | 10240 | 473088 |
| TC | [1] | 200704 | 262144 | 1034 | 463882 |
| TC | [4, 4] | 200704 | 262144 | 4152 | 467000 |
| TC | [8] | 200704 | 262144 | 8272 | 471120 |
| TC | [64] | 200704 | 262144 | 66176 | 529024 |
| TC | [256, 256] | 200704 | 262144 | 330240 | 793088 |
| JOINT | Linear readout (no hidden layers) | 200704 | 262144 | 10240 | 473088 |
| JOINT | [1] | 200704 | 262144 | 1034 | 463882 |
| JOINT | [8] | 200704 | 262144 | 8272 | 471120 |
| JOINT | [16, 64] | 200704 | 262144 | 18048 | 480896 |
| JOINT | [32] | 200704 | 262144 | 33088 | 495936 |
| JOINT | [256, 256] | 200704 | 262144 | 330240 | 793088 |
| JOINT_logits | Linear readout (no hidden layers) | 200704 | 262144 | 10240 | 473088 |
| JOINT_logits | [1] | 200704 | 262144 | 1034 | 463882 |
| JOINT_logits | [4, 4] | 200704 | 262144 | 4152 | 467000 |
| JOINT_logits | [8] | 200704 | 262144 | 8272 | 471120 |
| JOINT_logits | [64] | 200704 | 262144 | 66176 | 529024 |
| JOINT_logits | [256, 256] | 200704 | 262144 | 330240 | 793088 |
| Output-aware SAE | Linear readout (no hidden layers) | 200704 | 262144 | 10240 | 473088 |
| Output-aware SAE | [1] | 200704 | 262144 | 1034 | 463882 |
| Output-aware SAE | [4, 4] | 200704 | 262144 | 4152 | 467000 |
| Output-aware SAE | [8] | 200704 | 262144 | 8272 | 471120 |
| Output-aware SAE | [64] | 200704 | 262144 | 66176 | 529024 |
| Output-aware SAE | [256, 256] | 200704 | 262144 | 330240 | 793088 |
| Random | Linear readout (no hidden layers) | 200704 | 262144 | 10240 | 473088 |

### Recursive majority · Input x

| Feature method | Widths | Prefix MACs | Encoder MACs | G MACs | Total MACs |
|---|---|---:|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 0 | 0 | 54 | 54 |
| RAW | [64] | 0 | 0 | 1856 | 1856 |
| RAW | [64, 16] | 0 | 0 | 2784 | 2784 |
| RAW | [64, 64, 64] | 0 | 0 | 10048 | 10048 |
| RAW | [256] | 0 | 0 | 7424 | 7424 |
| RAW | [256, 256, 256] | 0 | 0 | 138496 | 138496 |
| RAW | [494] | 0 | 0 | 14326 | 14326 |
| RAW | [547] | 0 | 0 | 15863 | 15863 |
| SAE | Linear readout (no hidden layers) | 0 | 13824 | 1024 | 14848 |
| SAE | [16, 16, 16] | 0 | 13824 | 8736 | 22560 |
| SAE | [16, 64] | 0 | 13824 | 9344 | 23168 |
| SAE | [64, 16] | 0 | 13824 | 33824 | 47648 |
| SAE | [64, 64] | 0 | 13824 | 36992 | 50816 |
| SAE | [256, 256, 256] | 0 | 13824 | 262656 | 276480 |
| TC | Linear readout (no hidden layers) | 0 | 13824 | 1024 | 14848 |
| TC | [1] | 0 | 13824 | 514 | 14338 |
| TC | [2] | 0 | 13824 | 1028 | 14852 |
| TC | [4] | 0 | 13824 | 2056 | 15880 |
| TC | [32] | 0 | 13824 | 16448 | 30272 |
| TC | [256, 256, 256] | 0 | 13824 | 262656 | 276480 |
| JOINT | Linear readout (no hidden layers) | 0 | 13824 | 1024 | 14848 |
| JOINT | [1] | 0 | 13824 | 514 | 14338 |
| JOINT | [16, 16, 16] | 0 | 13824 | 8736 | 22560 |
| JOINT | [16, 64] | 0 | 13824 | 9344 | 23168 |
| JOINT | [64, 64, 64] | 0 | 13824 | 41088 | 54912 |
| JOINT | [256, 256, 256] | 0 | 13824 | 262656 | 276480 |
| JOINT_logits | Linear readout (no hidden layers) | 0 | 13824 | 1024 | 14848 |
| JOINT_logits | [1] | 0 | 13824 | 514 | 14338 |
| JOINT_logits | [4] | 0 | 13824 | 2056 | 15880 |
| JOINT_logits | [4, 4] | 0 | 13824 | 2072 | 15896 |
| JOINT_logits | [64] | 0 | 13824 | 32896 | 46720 |
| JOINT_logits | [256, 256, 256] | 0 | 13824 | 262656 | 276480 |
| Output-aware SAE | Linear readout (no hidden layers) | 0 | 13824 | 1024 | 14848 |
| Output-aware SAE | [64] | 0 | 13824 | 32896 | 46720 |
| Output-aware SAE | [64, 16] | 0 | 13824 | 33824 | 47648 |
| Output-aware SAE | [64, 64] | 0 | 13824 | 36992 | 50816 |
| Output-aware SAE | [64, 64, 64] | 0 | 13824 | 41088 | 54912 |
| Output-aware SAE | [256, 256, 256] | 0 | 13824 | 262656 | 276480 |
| Random | Linear readout (no hidden layers) | 0 | 13824 | 1024 | 14848 |
| Random | [1] | 0 | 13824 | 514 | 14338 |
| Random | [4] | 0 | 13824 | 2056 | 15880 |

### Recursive majority · First hidden activation h1

| Feature method | Widths | Prefix MACs | Encoder MACs | G MACs | Total MACs |
|---|---|---:|---:|---:|---:|
| RAW | Linear readout (no hidden layers) | 6912 | 0 | 512 | 7424 |
| RAW | [4, 4] | 6912 | 0 | 1048 | 7960 |
| RAW | [8] | 6912 | 0 | 2064 | 8976 |
| RAW | [16] | 6912 | 0 | 4128 | 11040 |
| RAW | [16, 16] | 6912 | 0 | 4384 | 11296 |
| RAW | [256, 256] | 6912 | 0 | 131584 | 138496 |
| RAW | [510] | 6912 | 0 | 131580 | 138492 |
| RAW | [512] | 6912 | 0 | 132096 | 139008 |
| SAE | Linear readout (no hidden layers) | 6912 | 131072 | 1024 | 139008 |
| SAE | [4, 4] | 6912 | 131072 | 2072 | 140056 |
| SAE | [8] | 6912 | 131072 | 4112 | 142096 |
| SAE | [16, 16] | 6912 | 131072 | 8480 | 146464 |
| SAE | [16, 64] | 6912 | 131072 | 9344 | 147328 |
| SAE | [256, 256] | 6912 | 131072 | 197120 | 335104 |
| TC | Linear readout (no hidden layers) | 6912 | 131072 | 1024 | 139008 |
| TC | [1] | 6912 | 131072 | 514 | 138498 |
| TC | [16] | 6912 | 131072 | 8224 | 146208 |
| TC | [16, 16] | 6912 | 131072 | 8480 | 146464 |
| TC | [64, 64] | 6912 | 131072 | 36992 | 174976 |
| TC | [256, 256] | 6912 | 131072 | 197120 | 335104 |
| JOINT | Linear readout (no hidden layers) | 6912 | 131072 | 1024 | 139008 |
| JOINT | [1] | 6912 | 131072 | 514 | 138498 |
| JOINT | [2] | 6912 | 131072 | 1028 | 139012 |
| JOINT | [4] | 6912 | 131072 | 2056 | 140040 |
| JOINT | [32] | 6912 | 131072 | 16448 | 154432 |
| JOINT | [256, 256] | 6912 | 131072 | 197120 | 335104 |
| JOINT_logits | Linear readout (no hidden layers) | 6912 | 131072 | 1024 | 139008 |
| JOINT_logits | [1] | 6912 | 131072 | 514 | 138498 |
| JOINT_logits | [8] | 6912 | 131072 | 4112 | 142096 |
| JOINT_logits | [32] | 6912 | 131072 | 16448 | 154432 |
| JOINT_logits | [128] | 6912 | 131072 | 65792 | 203776 |
| JOINT_logits | [256, 256] | 6912 | 131072 | 197120 | 335104 |
| Output-aware SAE | Linear readout (no hidden layers) | 6912 | 131072 | 1024 | 139008 |
| Output-aware SAE | [8] | 6912 | 131072 | 4112 | 142096 |
| Output-aware SAE | [16] | 6912 | 131072 | 8224 | 146208 |
| Output-aware SAE | [16, 16] | 6912 | 131072 | 8480 | 146464 |
| Output-aware SAE | [16, 64] | 6912 | 131072 | 9344 | 147328 |
| Output-aware SAE | [256, 256] | 6912 | 131072 | 197120 | 335104 |
| Random | Linear readout (no hidden layers) | 6912 | 131072 | 1024 | 139008 |
| Random | [1] | 6912 | 131072 | 514 | 138498 |

</details>


<details><summary>Provenance</summary>

- Training run `20261214t181058z-640144cb-47cd-4ca5-972e-39d4d1a81067` on main · [Training commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/0de19c49aff01fabf2d9ae420ad42ea9119579db) `0de19c49aff01fabf2d9ae420ad42ea9119579db`
- Report `20261215t023223z-8f9e86fc-c8e7-49b2-812c-e5c48d1ac4de` · [Plotting commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/317e8d9e0c596caa4a1e0f8679ce756a3dc6880d) `317e8d9e0c596caa4a1e0f8679ce756a3dc6880d`
- [Configuration](https://github.com/rana-shahout/mlp-feature-circuits/blob/0de19c49aff01fabf2d9ae420ad42ea9119579db/configs/framework/feature-mlp-distillation-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/317e8d9e0c596caa4a1e0f8679ce756a3dc6880d/src/framework/direction1/feature_distillation/presentation.py)

</details>

<!-- managed-research-gallery {"date": "2026-12-15", "images": {"dnf-h1.png": "5135ec9ac229dbe7380a04290e28b9964bf98b324ecaee0ec12bf94c55774ccc", "dnf-x.png": "9c7207725af7e745d258176d34fb4075447ab66c234af84fae5f5012547c63d2", "mnist-h1.png": "63cbd51db37cbcb820d3268f08d1143ebb956a68d71fd09bfa197f6cbbdab28d", "mnist-x.png": "52a19eb6f6292ddfefc5b67e198f2a04895f202cd61dbdbb7135882e7c40aa9f", "recursive-majority-h1.png": "3167d2c27b2e8d768de72f8d56c2e1d822d4258ff7f7d477fc949b36a958bebf", "recursive-majority-x.png": "d195b10eecbf3fefb7323dd56d534c4a63d1447037b851492da155d8ff48376c"}, "protocol": "feature-mlp-distillation-v1", "run": "20261215t023223z-8f9e86fc-c8e7-49b2-812c-e5c48d1ac4de", "sha": "317e8d9e0c596caa4a1e0f8679ce756a3dc6880d", "source_run": "20261214t181058z-640144cb-47cd-4ca5-972e-39d4d1a81067", "training_commit": "0de19c49aff01fabf2d9ae420ad42ea9119579db"} -->
