# Minimal teachers

[All studies](../../README.md)

**Two signed formulas, MNIST, majority T2/T4 and absolute value** · Completed 2026-12-16 UTC

Width validation uses two screen seeds and five fresh paired confirmations. Points show measured widths. Bars show confirmation sample SD. The dotted line marks the retained width. A seed passes on or above the accuracy cutoff, or on or below 0.001 NMSE. Qualification requires four passes and a passing wide reference. Both exactly-one cohorts missed the floor. The T4 SD extends above 100%. The width-128 absolute-value SD extends below zero and is truncated on the log axis. Zero denotes affine. Decoder results use one separate development seed at x on SELECT. Reconstruction retains the teacher. N/A indicates an unavailable route.

TEST and held-out challenges remain sealed. The official MNIST test set has prior exposure.

- Source run `20261216t170630z-f5004e31-db9c-4fc6-a5c5-724236cfcc97` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/dc2246bea4b69abc57561777e7bf12b0dd2bce76) `dc2246bea4b69abc57561777e7bf12b0dd2bce76`
- [Configuration `minimal-teachers-v1`](https://github.com/rana-shahout/mlp-feature-circuits/blob/dc2246bea4b69abc57561777e7bf12b0dd2bce76/configs/framework/minimal-teachers-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/dc2246bea4b69abc57561777e7bf12b0dd2bce76/src/framework/direction1/minimal_teachers/report.py)

### or · width

![or · width](or-width.png)

### or · decoder

![or · decoder](or-decoder.png)

### exactly-one · width

![exactly-one · width](exactly-one-width.png)

### exactly-one · decoder

![exactly-one · decoder](exactly-one-decoder.png)

### overlap-or · width

![overlap-or · width](overlap-or-width.png)

### overlap-or · decoder

![overlap-or · decoder](overlap-or-decoder.png)

### overlap-exactly-one · width

![overlap-exactly-one · width](overlap-exactly-one-width.png)

### overlap-exactly-one · decoder

![overlap-exactly-one · decoder](overlap-exactly-one-decoder.png)

### mnist · width

![mnist · width](mnist-width.png)

### mnist · decoder

![mnist · decoder](mnist-decoder.png)

### majority-t2 · width

![majority-t2 · width](majority-t2-width.png)

### majority-t2 · decoder

![majority-t2 · decoder](majority-t2-decoder.png)

### majority-t4 · width

![majority-t4 · width](majority-t4-width.png)

### majority-t4 · decoder

![majority-t4 · decoder](majority-t4-decoder.png)

### absolute · width

![absolute · width](absolute-width.png)

### absolute · decoder

![absolute · decoder](absolute-decoder.png)

<!-- managed-research-gallery {"date": "2026-12-16", "images": {"absolute-decoder.png": "af51dbbd334820e9f7d6b09415a756688fed526d67a3d599772c1dc43134023b", "absolute-width.png": "fde96aa3d3d7ef2b9f83153d748c155104d9e2cbe2e04479f9ec1c15c1d8d032", "exactly-one-decoder.png": "dec6932e2519a60ef58e477e01c4c3151f47b1e38899043a166d0ebf51c8f8e4", "exactly-one-width.png": "ad0d69e71745dcb6ca2def0ee41925dc23febe722996ca838f4cf58fbdfa2f15", "majority-t2-decoder.png": "b10fbfcf19b82610446c1a0412c14778cf9e62f66c86979dc640c4a23f4fb009", "majority-t2-width.png": "7ce49da063e03d0735bd67e2fdac299e79301870d7537a6af7cab2b8371a1303", "majority-t4-decoder.png": "f6af5af286df7b500895a4f9560f0462123e1e28c91c169ee51508784f64ffe4", "majority-t4-width.png": "12709eb5d837ac9e942a0d5f3e3393f8974662162c3c6c9df202419cd3ee2339", "mnist-decoder.png": "e5f5b4f103ca791c5dec71d1ce8a42d0465298145d1c34d676fb2621bbcc7ae6", "mnist-width.png": "9b8406a75b3fd9edef2d42827a7ef4a1afbd8bc1923ae9838aa33d1d8e8dbbd8", "or-decoder.png": "bfa785d3a9a8673ab2777f23f7423fd66d06cd99bab9be9847b3fca89a4345e0", "or-width.png": "28468dc8ce8f2ddc24f4768e7bafeb1321d1a642335a584c220a66c9c0dbdabc", "overlap-exactly-one-decoder.png": "01ded772edb7266e70d8a81498f6392336b048610dc0bfc0c47e972e2a617a3c", "overlap-exactly-one-width.png": "d9351bb7abce60aa477baebf40852e181defd905117d729a8c10594e4856250e", "overlap-or-decoder.png": "55adf60b8d69e98b312acc51e0f9d35e895a57faae91e822be34777d32bd5227", "overlap-or-width.png": "1351aba17243b1b0c813162665066d4c7b742e57bc8026c79aadcc3c0ec593eb"}, "protocol": "minimal-teachers-v1", "run": "20261216t170630z-f5004e31-db9c-4fc6-a5c5-724236cfcc97", "sha": "dc2246bea4b69abc57561777e7bf12b0dd2bce76"} -->
