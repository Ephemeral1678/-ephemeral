# Push-T released 50-case reproduction

Official DINO-WM Push-T checkpoint on the released validation sampler.

## Protocol

- 50 fixed cases, seeds 99–148, one initial/goal pair per seed.
- Released protocol: up to 75 environment steps (3 MPC rounds × 5 model steps; early stop on success).
- Planner: 300 candidates, 30 elites, 30 CEM optimization steps, model horizon 5, frameskip 5.
- Success follows the upstream `PushTWrapper.eval_state`: joint position error < 20 and wrapped block-angle error < 20°.

## Results

| Checkpoint | Successes | Success rate | Paper (Table 1) | Gap |
|---|---:|---:|---:|---:|
| 25 env steps (first MPC round; improvement baseline) | 44/50 | 0.88 | — | — |
| 50 env steps (cumulative) | 45/50 | 0.90 | — | — |
| 75 env steps (released protocol, final) | 45/50 | 0.90 | 0.90 | 0.00 |

Seed 125 fails at 25 steps and passes at 50 steps; no further case changes at 75 steps.
Total measured case time in this run: 6179.4 s (about 103 minutes) on one A10.

## Files

- `summary.json` — full 50-case result summary, including per-case metrics.
- `runner.log` — runner output for the 50-case sweep.
- `../reproduction_table.csv` — the comparison table in machine-readable form.
- `../pusht_failure_analysis/` — failure analysis, per-case 25-step metrics and evidence archive.

## Provenance

Extracted from `../pusht_failure_analysis/pusht_failure_evidence_20261205.zip`
(SHA-256 `a08d0280836890b514dd57f7227b39e3cb530747b2388f3d87d1ff42f17bc423`),
which archives CloudStudio run `20261205_pusht_released_50`.
