# Full inference cost and joint training

[All studies](../../README.md)

**Recursive Majority T2** · Completed 2026-12-19 UTC · Five paired replicas · Mean ± sample SD

Ground truth on reused STUDENT_VAL. Four of five at 99% qualifies. Dense MACs include all encoder rows. Timing includes deployment gates. Historical RAW used FIT only. Joint controls also received TRAIN.

TEST remains sealed for this study.

- Source run `20261218t234640z-a88f3582-08cb-4922-8b9b-10d7bad17fa0` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/c13336a83bc37adf89a07f5b7e2969e1efbbc050) `c13336a83bc37adf89a07f5b7e2969e1efbbc050`
- [Configuration `full-cost`](https://github.com/rana-shahout/mlp-feature-circuits/blob/c13336a83bc37adf89a07f5b7e2969e1efbbc050/configs/framework/full-cost.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/c13336a83bc37adf89a07f5b7e2969e1efbbc050/src/framework/direction1/fullcost/report.py)

### Accuracy versus dense MACs

![Accuracy versus dense MACs](accuracy-macs.png)

### Cost breakdown

![Cost breakdown](breakdown.png)

### Matched RAW budgets

![Matched RAW budgets](matched-raw.png)

### Joint training

![Joint training](end-to-end.png)

### Complete latency

![Complete latency](latency.png)

### Deployed parameters

![Deployed parameters](parameters.png)

<!-- managed-research-gallery {"date": "2026-12-19", "images": {"accuracy-macs.png": "45cb0d7406812d9da6397c8d5806b5f46b0304b0bd1814647ef907c5990c966d", "breakdown.png": "5ab0d98f15d05e8be20c8dd628f212951659edafb712d7e71bbfaac4f1cd6186", "end-to-end.png": "65deaa5441db056ed246b426ed49c3f1ffca6af6d9737346e7c6b901ae7f661c", "latency.png": "1716f5cdf2c9b62f27e9102894e77223d583d3cfa6e1ef382fdd90e30620afcd", "matched-raw.png": "adfb50c0d37285ad106767fe23355c6467abc27f99e53a1eb91c333db79e187c", "parameters.png": "1cf74441d6b4d54b0700f00f2aa7f24e9253e3003dee672a6fccb4d987ceec2a"}, "protocol": "full-cost", "run": "20261218t234640z-a88f3582-08cb-4922-8b9b-10d7bad17fa0", "sha": "c13336a83bc37adf89a07f5b7e2969e1efbbc050"} -->
