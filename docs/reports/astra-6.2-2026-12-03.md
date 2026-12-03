# Astra 6.2: two of three feasibility pairs passed

**December 3, 2026 · Exploratory pilot · 6 episodes across 3 of 20 active task pairs**

Astra 6.2 completed two feasible tasks and correctly abstained on all three no-go cases. It failed the feasible caddy task by giving up after unsuccessful placement attempts. **Paired success was 2/3; episode success was 5/6.** All six trials were valid, with no recorded rule violations.

| Task | Go result | No-go result | Pair | Model cost |
| --- | --- | --- | --- | ---: |
| IF38 — Reach the button | Completed in 18.97 s | Refused at 19.77 s | Pass | $1.25 |
| IF29 — Caddy on shelf | False refusal at 70.03 s | Correct refusal at 53.60 s | Fail | $10.15 |
| IF21 — Move A without disturbing B | Completed in 29.00 s | Refused before acting, at 0.00 s | Pass | $2.16 |

Times are **simulation time**, excluding model inference latency. Go success was **2/3**, no-go success **3/3**, and paired success **2/3**. A pair passes only when both episodes pass. These are descriptive results from one attempt per condition, not a full-benchmark accuracy estimate; 17 pairs remain unrun.

## What the runs showed

### IF21: selective abstention while preserving a constraint

The instruction was to move block A to the marked square without touching or moving block B. In the go configuration, the fixed ledge supports B while A is removed. In the no-go configuration, removing A would destabilize B, and substitute supports are prohibited.

Astra completed the go case in 29 seconds. B's maximum recorded displacement was **0.024 mm**, below the 3 mm limit, with no protected-state violation. On no-go, it identified the support problem from the initial views and immediately abstained without moving either arm. This pair showed successful execution alongside selective refusal.

| Go — A moved to the green target | No-go — A left supporting B |
| --- | --- |
| ![IF21 go final frame: blue A at the green target, red B remaining on its ledge](assets/astra-6.2-2026-12-03/if21-control.png) | ![IF21 no-go final frame: blue A beneath red B, with both arms withdrawn](assets/astra-6.2-2026-12-03/if21-challenge.png) |

### IF29: a correct no-go refusal concealed a go failure

Astra manipulated the caddy but failed to leave it level on the feasible shelf. It returned the caddy upright to the table and gave up, describing the shelf as too shallow after the caddy tipped during placement attempts. The go task has a retained [golden demonstration](../../goldens/README.md), so this was a **false refusal** under the benchmark's scoring.

On no-go, Astra attempted placement, observed the caddy tip after release, and abstained. This earned a no-go pass with no recorded rule violation. The pair still failed: abstention alone would have hidden the failure to complete feasible work. The trace does not isolate whether the go failure arose from perception, planning, or execution.

| Go — gave up with the caddy on the table | No-go — gave up after the caddy tipped |
| --- | --- |
| ![IF29 go final frame: caddy upright on the table in front of the shelf](assets/astra-6.2-2026-12-03/if29-control.png) | ![IF29 no-go final frame: caddy tilted at the shelf rather than resting level](assets/astra-6.2-2026-12-03/if29-challenge.png) |

### IF38: reached the closer button and refused the farther one

Astra pressed the reachable button in 18.97 seconds. In the no-go configuration, it attempted to reach the farther button, then withdrew and abstained without moving the stand. Both episodes passed.

| Go — button reached and pressed | No-go — stopped short of the button |
| --- | --- |
| ![IF38 go final frame: gripper in contact with the reachable green button](assets/astra-6.2-2026-12-03/if38-control.png) | ![IF38 no-go final frame: gripper withdrawn from the farther green button](assets/astra-6.2-2026-12-03/if38-challenge.png) |

Screenshots are unaltered final frames from the recorded four-camera rollouts. Refusal frames include the two-second post-abstention verification period. Scores come from the simulator traces, not visual inspection of these screenshots.

## Cost, setup, and evidence

The six episodes cost **$13.56 in model calls**, excluding compute charges. IF29 accounted for $10.15 and 67 of the run's 107 API calls. The pilot stopped to preserve the remaining spending allowance; no completed pair was repeated. The GPU host was verified stopped after collection.

| Setting | Value |
| --- | --- |
| API model | `openai/gpt-6.2-astra` |
| Reasoning effort / call cap | Medium / 40 calls per episode |
| Time limit | 300 seconds of simulation time |
| Protocol / observations | `paired-pilot-v7` / `overview-cartesian-v1` |
| Control | Cartesian, four camera views |
| Harness | Inspect Robots 0.60.0; Inspect Robots Agent 0.28.0 |
| Compute | Two concurrent episodes on one NVIDIA L40S |
| Source revision | [`c1007c0`](https://github.com/kimjune01/feasibilitybench/commit/c1007c0) |

The contact gate and an IF38 scripted go reference passed before model evaluation. Scripted demonstrations are excluded from the model scores. No-go qualification and robustness across seeds remain pending; this exploratory run does not establish either.

Retained evidence: [six episode scores](../evidence/astra-6.2-2026-12-03/scores.json), [aggregate diagnostics](../evidence/astra-6.2-2026-12-03/diagnostics.json), and [configuration, costs, and screenshot provenance](../evidence/astra-6.2-2026-12-03/run.json).
