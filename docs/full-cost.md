# Phase 5 · Full computational cost

[Settings](../configs/framework/full-cost.yaml) · [Encoder protocol](budgeted-encoders.md) · [Deployment](budgeted-replay.md) · [Readouts](paired-readouts.md)

## Locked comparisons

Recursive Majority T2 binary truth only. Preserve the five corresponding encoder and readout seeds, checkpoint hashes, row order, threshold and FIT scaling. No refits of prior models. Compare TC 23 K17 + 3, dense TC 23 + 8 and JOINT 34 K26 + 10 against RAW 28, RAW 47 (observed perfect reference), historical qualified 43 and largest RAW fitting each dense budget. Compute 27d + (d+2)k, giving 696, 821 and 1278 versus 29m, hence m = 24, 28 and 44. Reuse all four RAW widths. Include other qualifying programs analytically. Keep reliable linear successes separate and list paired nonlinear successes where all valid linear paths miss.

Report ≥99% and separately 100% on previously exposed STUDENT_VAL (20k), four of five at one setting. Retain failures. Summarize paired differences by mean and sample SD, conditional on these selected settings. No TEST or challenges. Compare lower total MACs at qualification, paired accuracy at fixed budget and architecture, and latency per batch separately. These selected comparisons do not establish causation.

## Joint controls

Train all five listed architectures (d, gate K with zero meaning dense, readout width) from scratch. Center bits at .5, train both hidden layers and two output scores throughout. ReLU second layer. Use only class CE. Match both supervised stages, 60 shuffled TRAIN epochs with 500k rows in batches of 2048 and SELECT 20k checkpoint selection on CE divided by log(2), followed by up to 200 FIT epochs with 100k rows in batches of 1024 and TUNE 25k accuracy then CE, patience 40. Reset AdamW moments at transition, no decay, .006 reduced fivefold at midpoint in each stage. Evaluate every five epochs, retain partial batches. Match Phase 3 BatchTopK training and strict threshold calibration on first 8192 TRAIN examples, prioritize ±10% activity then loss or fallback by smallest miss. Record fallback. Joint features change during fitting so omit interlayer FIT standardization. Use transferred rates without extra tuning. Historical RAW saw FIT only. Joint controls receive the same labeled examples as the staged pipelines but update more weights, lack auxiliary losses and inherit no development search. Report training exposure separately.

## Measurement and release

Pilot a short gated fit on a distinct pair using WIDTH and smoke test historical inference before scaling. Require independent science and testing approval of identical code. Compare optimized float32 prediction from resident raw bits on one CPU thread and one GPU per device series, synchronize GPU calls. Verify against frozen reference before timing and disclose numerical discrepancies. Measure separate components and complete calls with 20 warmups and 100 repetitions per batch. Report median, spread and throughput. Count all dense rows, biases, gates, normalization and storage without training decoders. No sparse arithmetic credit. Small kernel overhead limits generalization. Lock evidence, audit both formats, publish through the shared publisher and stop for Rana.
