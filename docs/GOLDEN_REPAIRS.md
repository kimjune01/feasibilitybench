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
