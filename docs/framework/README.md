# Shared-teacher pilot implementation

See the [specification](../../SPEC.md) for the complete design. The current CPU
configs in `configs/framework` are `pilot.yaml` (DNF), `digits.yaml`,
`gelu.yaml`, and `swiglu.yaml`. The CLI distinguishes the common continuous
region target from downstream classification accuracy.

The following planning commands are safe outside an allocation.

```bash
python -m src.framework doctor --config configs/framework/pilot.yaml
python -m src.framework plan --config configs/framework/pilot.yaml
```

The `run` command takes `--config` and `--run-id` and requires a Slurm
allocation. Outputs are written below `$MLP_RUNS/framework`. A run ID must be
unused. `report --run-dir RAW_RUN_DIR` regenerates the raw report from saved
rows, timing repetitions, and edit metrics. Exported `.pt` programs can be
loaded using torch in a trusted environment and called with native region
inputs. PyTorch pickle artifacts should only be loaded from trusted sources.

This implementation covers vector trees, both induced affine sites, the
constrained and matched controls, a native-guided bridge, a dense diagnostic,
and DNF persistent coefficient edits. Current measurements are pilot evidence.
Optimizer-state resume, the full cost/interpretation inventory, and the
optional historical checkpoint adapter remain incomplete.

The historical `sae_bridge_study`, `sae_jsae_study`, `transformer_sae_study`,
`transformer_c1_local_study`, and `cd_cost_study` companion files were absent
from the supplied bundle and checkout. The supplied Nir source is stored under
`references/nir/` for provenance. Framework modules do not import it.

The CPU batch entry point is `scripts/slurm/framework.sbatch CONFIG RUN_ID`.
Register each run and freeze its configuration before submission under the
results convention in AGENTS.md.

## Replication design

Keep the initial teacher/split comparison paired across all three directions.
Use separate teacher seeds 43, 44, and 45 with a fixed benchmark split.
For each teacher, run feature/program seed pairs (2043, 3043) and (2044, 3044)
after immutable teacher/cache reuse across runs is implemented. Treat teacher
seeds as the independent units. Keep individual paired points, including any
infeasible requested densities. The current single-run CLI can resolve each arm
individually. It has no cross-run teacher cache and does not yet enforce the full
replication dependency graph.
