# Golden-run repair notes

This follows [interface-driven code scavenging](https://www.june.kim/interface-driven-code-scavenging): use an observed failure to define the contract, find a matching implementation, and retain the checks and provenance. These are simulator reference repairs, not changes to task geometry or the success rubric.

## IF06: preserve the grasp while drawing the linkage

**Live failure.** On `c2c6469`, the canonical go reference grips the knob at step 180. Its first 53 mm carrying command loses contact by step 191. Subsequent body-relative commands chase the unheld knob until IK fails at step 360. Evidence: `results/golden-references-20261202/IF06/tasks/IF06/`, including video, state trace, and the detailed Inspect error. The existing eight-attempt IK solve cannot restore a lost grasp. No superseding PR or issue existed in this repository when checked; the owner requested repairs during golden collection.

**Contract.** Given the existing grasp and Cartesian route, emit small carrying setpoint increments with the gripper kept closed, preserve all route endpoints, and remain inside the existing five-minute budget. A unit-test pass is not evidence that the physical repair works.

| Candidate | Matching behavior | Decision |
| --- | --- | --- |
| Inspect Robots, [speed-limited playout](https://github.com/robocurve/inspect-robots/commit/0ac81216c0e0fd032e78d198ca0b16a9c3aca8dd), MIT | Divides absolute moves into bounded increments rather than jumping to a distant target | Reuse the behavior in the existing reference waypoint generator; no dependency upgrade or copied implementation |
| RLBench, [demo collection at 02720bb](https://github.com/stepjam/RLBench/blob/02720bba4c73fe02eb75df946b8791b806028a9d/rlbench/backend/scene.py) | Executes waypoint paths and requires task success before accepting a demo | Useful comparison for evidence acceptance, but its PyRep planner and custom license make it unsuitable as a code transplant here |

**Repair lineage.** Inspect Robots [issue 92](https://github.com/robocurve/inspect-robots/issues/92) and [PR 93](https://github.com/robocurve/inspect-robots/pull/93) introduced speed-limited playout. [PR 224](https://github.com/robocurve/inspect-robots/pull/224) later moved pacing into per-dimension native units. [PR 599](https://github.com/robocurve/inspect-robots/pull/599) records a separate grasp-loss cause: replacing held gripper targets with lagging measurements. Our reference already preserves its commanded grip, so that part does not need transplanting. The [MIT license](https://github.com/robocurve/inspect-robots/blob/0e37878aa2438294478ae7447e0ac7b7bfa5fad2/LICENSE) was checked; this patch independently implements the bounded-motion idea.

**Adoption boundary.** Only `linkage_draw` in `bench/reference.py` subdivides its existing carry segments into at most 2 mm increments, held for six control steps each. Grasp, route, final force regulation, release, geometry, and scoring stay the same. `tests/test_reference.py` checks increment bounds and the retained grip. Existing linkage and reference tests also run.

- **Claim:** IF06's reference no longer commands an initial 53 mm carrying jump.
- **Roots:** `bench/reference.py::linkage_draw`; `tests/test_reference.py::LinkageReference.test_linkage_carry_uses_small_steps_to_preserve_the_knob_grasp`.
- **Check:** `uv run --extra scene-authoring --extra geometry-checks python -m unittest tests.test_reference tests.test_linkage` (41 tests passed).
- **Kill condition:** Any carry increment exceeds 2 mm, changes the closed-grip command, or fails to reach an original route endpoint.

The GPU retry is the acceptance test for physical success. Its result will be recorded before claiming this repair produces a golden.

## Exhausted references: bounded failure, not a stationary five-minute wait

**Live failure.** IF10 and IF17 finish their reference plans without satisfying placement, then continue holding still past 2,000 physics steps on current `main`. Their videos and traces remain under the same baseline batch. The model's full scoring window is appropriate for model evaluation; it is not useful for deciding whether an exhausted reference can supply a golden. A wall-clock kill would lose a normal error report, so it is not an equivalent replacement.

**Matching contract.** RLBench's `Scene.get_demo` finishes its waypoint path, allows a bounded settling wait, then raises `DemoError` if success is still false ([source, lines 433–451](https://github.com/stepjam/RLBench/blob/02720bba4c73fe02eb75df946b8791b806028a9d/rlbench/backend/scene.py#L433)). This inspires the failure behavior only; no RLBench expression or planner is copied under its custom license.

**Local boundary.** `finish_window(..., reference=True)` allows five simulated seconds after an explicit reference stop. It raises a reference failure if physical completion has not occurred. The runner enables this flag only for `--reference`. Models, probes and idle baselines retain their existing scoring windows. A failed reference remains ineligible as a golden; this does not turn an unfinished run into a valid model score.

- **Claim:** Reference failure is bounded while model scoring is unchanged.
- **Roots:** `bench/inspect_adapter.py::finish_window`, `scripts/run_bench_trial.py`, `tests/test_bench_inspect.py::ReferenceFinishTests`.
- **Check:** `uv run --extra scene-authoring --extra geometry-checks python -m unittest tests.test_bench_inspect tests.test_cartesian_adapter tests.test_monitor` (40 tests, two optional-agent skips).
- **Kill condition:** An unsuccessful stopped reference runs beyond 150 additional steps; a success inside that window is discarded; or a model stops before its original scoring window ends.

## IF24: retain the barrel during its sideways carry

**Live failure.** The baseline lifts the barrel successfully at step 240, loses contact during the next 13 cm horizontal move, and aborts on IK at step 420. The existing body-relative correction then follows an unheld barrel; extra IK restarts cannot fix that state. Evidence: `results/golden-references-20261202/IF24/tasks/IF24/`.

The same bounded-motion interface applies. Only `barrel_go`'s horizontal carrying segment is subdivided into at most 2 mm increments over six steps each. Its original endpoints, lift height, closed grip, seating move, and release remain unchanged. No task or physics parameters change.

- **Claim:** The sideways barrel carry no longer jumps directly to the mat.
- **Roots:** `bench/reference.py::barrel_go`; `tests/test_reference.py::BarrelCarryPacing`.
- **Check:** `uv run --extra scene-authoring --extra geometry-checks python -m unittest tests.test_reference` (28 tests passed).
- **Kill condition:** An increment exceeds 2 mm, the grip opens, or either original endpoint moves.

Physical acceptance still requires a successful GPU retry and a validated golden bundle.

## IF10 and IF17: vertical motion through tight clearances

Baseline traces reproduce distinct clearance failures. IF10 reaches the cover's seat but tips by about 3.3 degrees during its large descent and remains 2 mm proud after release. IF17 aligns the ring under the cap, then loses the grasp during the large upward move; the ring stays caught and tilted on the cap. Finishing the plans and waiting does not recover either placement.

The local repair applies the same bounded Cartesian-segment behavior to the cover's descent and the ring's lift past the cap. Both preserve the original endpoints and alignment tolerances, using at most 2 mm increments. The approach, grip, later movements, release, scene and scoring stay unchanged. Tests `ClearanceApproachPacing` check direction, increments, endpoint positions and tolerances; the reference and scene suites remain the local regression checks. Physical success requires the GPU retries, not those unit tests.


## GPU acceptance results

All six targeted retries succeeded under the original physical scoring and force limits:

| Task | Baseline failure | Successful retry |
| --- | --- | --- |
| IF06 | Lost knob grasp, then IK failure | 1,686 steps / 56.20 s |
| IF24 | Lost barrel during sideways carry | 690 steps / 23.00 s |
| IF10 | Cover tipped on its seat | 526 steps / 17.53 s |
| IF17 | Ring caught on cap and exceeded force limit | 546 steps / 18.20 s |
| IF25 | Box carry exceeded sustained force limit | 979 steps / 32.63 s |
| IF29 | Caddy tipped during descent | 528 steps / 17.60 s |

IF25's peak sustained per-arm force fell from 18.82 N to 6.32 N, below the existing 12 N limit. Its horizontal two-arm carry now uses the same small increments; both hand targets remain synchronized. IF29 uses an aligned stepped descent. `RemainingCarryPacing` tests these two contracts, and the existing caddy test still requires horizontal motion to clear the backboard.

The [golden registry](../goldens/README.md) links the archives and exact source revisions. Videos, traces and physical scores were independently checked by the golden validator; no model API calls were used. The final repair suite ran 525 tests with four optional skips. A further eight golden-packaging tests passed after adding the GPL license to archived source.

IF30, IF42 and IF46 remain unproven. A failed reference is not evidence of physical impossibility, and no geometry or scoring threshold was relaxed to create a golden.
