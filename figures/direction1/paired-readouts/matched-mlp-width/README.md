# Phase 4 · Matched MLP widths

[Vector PDF](accuracy.pdf) · [Numerical results](accuracy.csv)

![Validation accuracy by downstream hidden width for three encoder configurations](accuracy.png)

Each point shows mean ground-truth accuracy on the reused Recursive Majority T2
STUDENT_VAL split. Bars span one sample SD across five paired seeds. Only
widths confirmed for every curve appear. RAW (27 inputs) and Oracle L1
(nine first-level outputs) repeat across panels. The 99% line is a reference.
Phase 4 qualification requires four of five seeds to reach 99% individually.

The CSV identifies the panel configuration and gives each seed pair in
encoder/readout order, accuracy in percent and SD in percentage points.
Small error bars can fall inside markers.

Source run `20261218t135123z-d3cebbde-916f-4fb0-8a66-dda882cbffe3`
used commit `5421b054abce43c38fd17acd757c86596718376e`.
To reproduce on an ORCD CPU allocation, run
`source setup.sh && python scripts/matched_mlp_width.py` from the repository root.
