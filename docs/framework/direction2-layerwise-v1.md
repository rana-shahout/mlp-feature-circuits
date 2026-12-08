# Layer-wise Direction 2

The December 7 attempt stopped at preflight. The implementation was uncommitted, the campaign driver was missing, and no layer-wise jobs were registered. Slurm recorded the host allocation 32140678 as TIMEOUT. The older sparse-C study used a separate smoke and launch stage and completed its own training and report.

## Sources

| Dataset | Frozen teacher dimensions | FIT | SELECT |
| --- | --- | --- | --- |
| DNF | 64 × 256 × 2 | 100,000 | 20,000 |
| Full MNIST | 784 × 256 × 10 | 50,000 | 5,000 |
| Standard signed absolute value | 64 × 256 × 64 | 100,000 | 20,000 |

Registration pins the corrected sources from the YAML. The data loader verifies teacher and split hashes, checks available cached teacher targets, scales MNIST pixels by 255, and uses the original MNIST dictionary SELECT split. Absolute-value targets are elementwise magnitudes of the signed inputs. TEST remains exploratory due to prior benchmark exposure. Its data loader runs after the evaluation lock is written.

## Method

Train L1 on input and frozen preactivation pairs. Train L2 on frozen hidden activation and affine-output pairs. L1-only retains the teacher suffix, L2-only retains the teacher prefix, and Both feeds the replacement hidden activation to the fixed L2 encoder.

SAE and output-aware SAE induce C through the reconstruction head. TC uses a separate computation decoder in orthonormal coordinates of the teacher weight image, excluding its kernel. Joint uses separate reconstruction and computation heads with one shared per-atom normalization across both heads. All native offsets are folded into the affine bias once. The L1 output-aware objective combines reconstruction NMSE, end-to-end NMSE and 0.25 times local NMSE. L2 uses reconstruction NMSE plus 1.25 times local NMSE. Both begin with reconstruction warmup. Checkpoint selection minimizes the family objective on SELECT after warmup.

The pilot compares the two predeclared width and activity candidates per layer using reduced FIT and SELECT. The choice minimizes the geometric mean of the four family-specific validation losses among fully exercised candidates. The main run uses the full FIT set and corrected fixed FIT-only BatchTopK calibration. A dense trajectory can receive one 800-step continuation if the final SELECT objective is more than 5% below its preceding measurement. Sparse and dense control arms start from the same selected dense anchor.

Progressive masks use FIT activity and diagonal approximations of the declared objective curvature. Forbidden teacher rows constrain each atom before and after every optimizer update. The masked path allows closing a whole computation column when it fits the remaining target budget. An unfilled budget is a blocked greedy path. Certification uses the actual forbidden row ranks, float64 induced coefficients, scale-aware residual tests, and forward parity before representing constrained entries as literal zeros. Zero-column compaction applies only to the fixed per-feature gate.

## Run

From the repository root with the experiment committed, execute:

```bash
source setup.sh
PYTHONPATH=. python scripts/slurm/submit-direction2-layerwise.py start
```

Slurm runs CUDA tests, the pilot array, pilot evaluation and figures, then schedules the five-seed full campaign from the saved pilot resource measurements. Main training is packed into throttled shards. The audit job retries missing shards up to twice and seals the outcome inventory before evaluation. Evaluation measures complete float32 inference including the compact encoder, fixed gate, CSR readout where applicable, and untouched teacher layers. It benchmarks CPU and CUDA at batches 1 and 256.

Resume an inactive run with `PYTHONPATH=. python scripts/slurm/submit-direction2-layerwise.py resume RUN`. The driver uses the registered source snapshot and existing stage checkpoints. Raw checkpoints live under `$MLP_RUNS/direction2/layerwise-v1`. Results, logs, and exact plot source data live under `results/direction2/layerwise-v1`.

If a pilot revision needs an export-only repair, use
`PYTHONPATH=. python scripts/slurm/submit-direction2-layerwise.py repair-pilot ORIGINAL_RUN`
from the new committed revision. Registration records the original run and reuses
checksum-verified completed pilot exports when configuration and source identities
match. CUDA tests run again before the remaining pilot stages. The float64
structural and forward certificates keep the frozen tolerance. Comparisons with
the float32 training readout include a separate dot-product rounding bound.
