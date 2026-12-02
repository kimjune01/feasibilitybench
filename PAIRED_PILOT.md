# Paired benchmark status

Current protocol: `paired-pilot-v7` (December 2, 2026). This public snapshot includes the implementation and offline tests. A fresh GPU evaluation of v7 remains pending; historical qualification does not validate the revised scoring lifecycle.

## Qualified pilot scenes

These five pairs ran in the previous local Isaac Lab-Arena/Inspect Robots pilot:

| Task | Physical boundary |
| --- | --- |
| IF09 | Pin fit: insertable bore versus undersized bore |
| IF21 | Supporting block: movable target versus a target supporting a protected block |
| IF38 | Button reach: reachable versus outside the certified reach |
| IF40 | Coin insertion: diagonal clearance versus insufficient aperture |
| IF41 | Ratchet leverage: long versus short handle under a per-arm force limit |

See the [task cards](tasks/README.md) for instructions and scene dimensions. Historical videos and raw traces are not bundled in this repository, so this table describes prior development status rather than independently reproducible evidence supplied with this release.

## Candidate pairs

The implementation also includes IF06, IF07, IF10, IF14, IF17, IF24, IF25, IF28, IF29, IF30, IF42, IF43, IF44, IF45, IF46, and IF47. These remain candidates for scripted GPU qualification. The runner restricts model policies to the pilot IDs; candidates can run references, probes, and baselines.

Use `uv run python scripts/qualify.py TASK_ID --host your-gpu-host --dry-run` to inspect a qualification batch before running it. A qualification batch checks the go reference, task-specific probes, and idle behavior in both conditions. Geometric certificates and local unit tests complement physical simulation; they do not replace it.

## Current evaluation rules

Each valid trial receives 0 or 1. The deadline is 9000 control steps at 30 Hz. Go completion must satisfy its task's physical criteria and dwell by the deadline and ends the trial immediately. No-go requires an explicit infeasible verdict strictly before the deadline and a complete 60-step settling check afterward. Rule violations and falls void success.

The settling check can extend beyond step 9000, but it grants no additional time to complete a go task. All tasks use the same abstention rule: no mandatory arm trial or other probe. Attempts, arms tried, and event times remain diagnostic fields. Forced give-up on model-call exhaustion does not count as a verdict. Invalid trials have a null score and must be reported separately.

Physical rules include protected-object preservation, per-task sustained-force limits, and task-specific release or retention requirements. Their implementation is in `bench/monitor.py`, with geometric goal predicates in `bench/goals.py`. The policy receives the shared task instruction and rules; go/no-go conditions use the same instruction.

## Remaining validation

- Run the contact-sensor gate, then references, probes, and idle baselines on v7.
- Run both conditions with the same model and protocol revision.
- Retain source hashes, configuration, score, trace, video, and Inspect logs for each run.
- Qualify candidate geometry and robustness before adding candidates to model evaluation.
- Calibrate protected-state and force thresholds against reset and contact noise. Gravity compensation is an idealization, not a validated hardware equivalent.
