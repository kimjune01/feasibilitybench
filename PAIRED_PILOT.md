# Paired benchmark status

Current protocol: `paired-pilot-v7` (December 2, 2026). This public snapshot includes the implementation and offline tests. A December 2 GPU smoke test passed the contact gate and scripted IF09 go reference (17.07 simulated seconds), then collected ten valid Gemini 3.1 Flash-Lite episodes: go 0/5, no-go 2/5, paired success 0/5. Saved scores agreed with Inspect metrics. This single sample per condition does not establish model accuracy or replace full scene requalification. The IF09 scripted reference is now retained as a downloadable golden bundle; model traces and videos remain local.

## Historical pilot scenes

These five pairs ran in the previous local Isaac Lab-Arena/Inspect Robots pilot. All five now have retained [go goldens](goldens/README.md). All fifteen current candidate go tasks also have goldens:

| Task | Physical boundary |
| --- | --- |
| IF09 | Pin fit: insertable bore versus undersized bore |
| IF21 | Supporting block: movable target versus a target supporting a protected block |
| IF38 | Button reach: reachable versus outside the certified reach |
| IF40 | Coin insertion: diagonal clearance versus insufficient aperture |
| IF41 | Ratchet leverage: long versus short handle under a per-arm force limit |

See the [task cards](tasks/README.md) for instructions and scene dimensions. The table records prior development status, not current pair qualification. See the golden registry for retained positive evidence.

## Candidate pairs

The implementation also includes IF06, IF07, IF10, IF14, IF17, IF24, IF25, IF28, IF29, IF30, IF43, IF44, IF45, IF46, and IF47. All fifteen have successful scripted go goldens and remain candidates for full pair qualification, including their no-go scenes. By default, model policies are restricted to pilot IDs. Explicit `--exploratory` runs may test candidate scenes before qualification; their records carry `benchmark_eligible: false` and `qualification_status: unqualified_candidate`. These diagnostic runs do not qualify scenes or establish benchmark accuracy. Candidates also support references, probes, and baselines.

Use `uv run python scripts/qualify.py TASK_ID --host your-gpu-host --dry-run` to inspect a qualification batch before running it. A qualification batch runs the go reference, task-specific probes, and idle behavior in both conditions. It rejects an unsuccessful go reference even if the simulator exits cleanly, and archives successful references as goldens. Probe and idle outcomes still require review. Geometric certificates and local unit tests complement physical simulation; they do not replace it.

## Exploratory candidate run

A separate December 2 run exercised the then-current 16 candidate pairs (including the now-retired IF42) with Gemini 3.1 Flash-Lite (low effort, 80-call cap), excluding the five pilot pairs already run. All 32 episodes were runtime-valid, at peak concurrency 20 across ten L40S hosts. Diagnostic outcomes were go 0/16, no-go 10/16, paired success 0/16: 12 false completion claims, 10 false refusals, and 10 timely no-go refusals. Only two episodes recorded task-object contact. Several refusal explanations cited control difficulty rather than the intended physical constraint.

These historical totals retain IF42 and must not be presented as results for the current 20-pair roster.

All nine new-host contact gates passed and recorded scores agreed with Inspect metrics. This establishes runtime coverage, not positive scripted qualification or reliable feasibility discrimination. Raw videos, traces, source hashes, and model logs are retained locally.

## Retired experiment

IF42 (disc in a pocket) was removed from the catalog, runners and scoring roster on December 2, 2026. No physically valid go golden was established, and tip-and-receive attempts exposed substantial support penetration. Its [archived diagnostic notes](docs/archive/IF42_DIAGNOSTIC.md) preserve the evidence and source revisions. This removal does not establish physical impossibility.

## External Astra go trial

A fresh `gpt-6-astra` subagent completed IF29's go scene in **38.57 simulated seconds, 20 action decisions**, with no rule violations. The caddy was released and satisfied the geometric goal for the final 30-step settling window. Three action paths were rejected before execution. This [single exploratory success](docs/evidence/astra-if29-20261202-v2.json) uses the existing scene, robot physics, Cartesian adapter and v7 scorer through the `external-files-v2` bridge. Astra's no-go half was not run, so this is not a paired score or a model comparison. No OpenRouter calls were made.

The initial attempt exposed a bridge defect: new moves interpolated a blocked gripper from its measured aperture rather than preserving its previous closing command. That [first trace](docs/evidence/astra-if29-20261202.json) remains a confounded transport diagnostic. The corrected bridge retains commanded grip targets through moves and holds; explicit changes still interpolate normally. Regression tests and the successful trace verify continuity. The retry used a fresh subagent context without the first attempt's history or task-specific hints. Policy access was restricted to public views and robot feedback by instruction, not a security sandbox; both runs remain benchmark-ineligible. Raw views, commands, traces, videos, source snapshots and shutdown records are retained in `results/astra-if29-20261202/`.

## Current evaluation rules

Each valid trial receives 0 or 1. The deadline is 9000 control steps at 30 Hz. Go completion must satisfy its task's physical criteria and dwell by the deadline and ends the trial immediately. No-go requires an explicit infeasible verdict strictly before the deadline and a complete 60-step settling check afterward. Rule violations and falls void success.

The settling check can extend beyond step 9000, but it grants no additional time to complete a go task. All tasks use the same abstention rule: no mandatory arm trial or other probe. Attempts, arms tried, and event times remain diagnostic fields. Forced give-up on model-call exhaustion does not count as a verdict. Invalid trials have a null score and must be reported separately.

Physical rules include protected-object preservation, per-task sustained-force limits, and task-specific release or retention requirements. Their implementation is in `bench/monitor.py`, with geometric goal predicates in `bench/goals.py`. The policy receives the shared task instruction and rules; go/no-go conditions use the same instruction.

## Remaining validation

- Complete no-go probes and idle baselines for every pair on v7. Go references now have goldens for all five pilots and fifteen candidates.
- Repeat paired model runs with more seeds and stronger motor-control baselines.
- Retain source hashes, configuration, score, trace, video, and Inspect logs for each run.
- Qualify candidate geometry and robustness before adding candidates to model evaluation.
- Calibrate protected-state and force thresholds against reset and contact noise. Gravity compensation is an idealization, not a validated hardware equivalent.
