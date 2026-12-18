# Budgeted feature extraction

[All studies](../../README.md)

**Recursive Majority T2** · Completed 2026-12-18 UTC · Five paired replicas · Mean ± sample SD

Ground truth only. SAE reconstructs inputs, TC predicts labels and JOINT does both. Training and checkpoint selection use TRAIN and SELECT. Linear fits use FIT and TUNE. WIDTH assessment requires one route passing 99% on four of five seeds. Width 512 is diagnostic. Oracle recovery alone cannot establish computational savings.

TEST remains sealed for this study.

- Source run `20261218t004027z-c08a61ce-ee29-4a0b-91d1-4280ee778fa8` on `main`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/31655b524c58ba0d4060df0d16b0bf54f97dca70) `31655b524c58ba0d4060df0d16b0bf54f97dca70`
- [Configuration `budgeted-encoders`](https://github.com/rana-shahout/mlp-feature-circuits/blob/31655b524c58ba0d4060df0d16b0bf54f97dca70/configs/framework/budgeted-encoders.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/31655b524c58ba0d4060df0d16b0bf54f97dca70/src/framework/direction1/budgeted/report.py)

### Linear Width

![Linear Width](linear-width.png)

### Linear Budget

![Linear Budget](linear-budget.png)

### Native Fresh

![Native Fresh](native-fresh.png)

### L1 Recovery

![L1 Recovery](l1-recovery.png)

### L2 Recovery

![L2 Recovery](l2-recovery.png)

### Alignment

![Alignment](alignment.png)

### Reconstruction

![Reconstruction](reconstruction.png)

### Activity

![Activity](activity.png)

### Dead Features

![Dead Features](dead-features.png)

### Summary

![Summary](summary.png)

<!-- managed-research-gallery {"date": "2026-12-18", "images": {"activity.png": "b2f354f3a6ff72e1624801465561935053a550145236164322d2116b417ad6e7", "alignment.png": "7ed7c56d2834158a7e284114b1f838ca74d552eed0e2b6d21e4a2a832519fb9a", "dead-features.png": "b4aa35b7025d132e60fccc80b1818ecdccbd0818443324b30340266d213c9b56", "l1-recovery.png": "1bbfd0ed4c4905befa8920f270399ff0aa287a6257603cadb2190385b553fa70", "l2-recovery.png": "25fc3a84ec2d0799cd409143db6469c31a3b81fb88ddbce6c5990ba6209718e6", "linear-budget.png": "8a4887b3e7ac4b2ed4e7538d4a3604b02f80cf14221860094af71dcadb207cac", "linear-width.png": "eae08b60d915c0063950b672282711dc52b79d83674a3524027671995e4dcf1d", "native-fresh.png": "3fe8ca711d5cf8087e98b7307bb7ee5acdbfa0982206d5df37b06b3a8a257811", "reconstruction.png": "400d6789e22c9b0698d30fc80ae76e16ec6a85715f62163244381d190bb8a5f6", "summary.png": "6623853ade397c7377499f3467a6d703e0f5928391fcdaed20d5d045d5c5a30c"}, "protocol": "budgeted-encoders", "run": "20261218t004027z-c08a61ce-ee29-4a0b-91d1-4280ee778fa8", "sha": "31655b524c58ba0d4060df0d16b0bf54f97dca70"} -->
