# Tree readouts

[All studies](../../README.md)

**DNF, MNIST, absolute value and majority T2/T4** · Completed 2026-12-15 UTC · Five paired replicas · Mean ± sample SD

Five paired replicas per cell. Each learner uses its own validation NMSE choice. RAW, SAE, TC, OA and JOINT use one site. JOINT predicts probabilities or continuous absolute-value outputs. JOINT_logits predicts logits. All primary readouts predict full teacher outputs. Readout arrays exclude the dense encoder and retained h1 prefix. Complete timing includes both. Crosses flag unavailable batch timings. Zero nodes denotes ridge.

These exploratory results use previously evaluated test data.

- Source run `20261214t205336z-2e1e8800-79ed-4b9f-b1cc-4991cfd25036` on `tree-readouts-v1`
- [Generating commit](https://github.com/rana-shahout/mlp-feature-circuits/commit/5aa46341751058041dbc43e0e480438bd246783d) `5aa46341751058041dbc43e0e480438bd246783d`
- [Configuration `tree-readouts-v1`](https://github.com/rana-shahout/mlp-feature-circuits/blob/5aa46341751058041dbc43e0e480438bd246783d/configs/framework/tree-readouts-v1.yaml) · [Plot code](https://github.com/rana-shahout/mlp-feature-circuits/blob/5aa46341751058041dbc43e0e480438bd246783d/src/framework/direction1/tree_readouts/report.py)

### dnf · task, fidelity, FIT and latency

![dnf · task, fidelity, FIT and latency](dnf.png)

### mnist · task, fidelity, FIT and latency

![mnist · task, fidelity, FIT and latency](mnist.png)

### absolute-value · task, fidelity, FIT and latency

![absolute-value · task, fidelity, FIT and latency](absolute-value.png)

### recursive-majority · task, fidelity, FIT and latency

![recursive-majority · task, fidelity, FIT and latency](recursive-majority.png)

### majority-t4 · task, fidelity, FIT and latency

![majority-t4 · task, fidelity, FIT and latency](majority-t4.png)

<!-- managed-research-gallery {"date": "2026-12-15", "images": {"absolute-value.png": "ac803261e63b7ed6bb9abbfae0902d12452e1a833de86a580c6c8cef5b3014b2", "dnf.png": "97e3813edb5f02e91889c4e60d20ff5d973f7737e78e44f1a24cb25ceda1c359", "majority-t4.png": "4001c63395208e966131783da9a442fb59d1c54720f50a97e1f5a36bb23124bc", "mnist.png": "3d0947e520a0543bb27f227d68b0e14e3e15ed8ed1cc7a2c873b7ac8c9798946", "recursive-majority.png": "d6f308c22a955f84157ab47dc28783eff336add2d2497203c583275e1ede09a8"}, "protocol": "tree-readouts-v1", "run": "20261214t205336z-2e1e8800-79ed-4b9f-b1cc-4991cfd25036", "sha": "5aa46341751058041dbc43e0e480438bd246783d"} -->
