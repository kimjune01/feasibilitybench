# Retired experiment: IF42 disc in a pocket

**Retired from the active benchmark on December 2, 2026.** We never established a physically valid go golden or a validated feasibility boundary. Later tip-and-receive attempts exposed several millimetres of support penetration. The catalog entry, scene, controllers, diagnostic scripts and task-specific tests have been removed. These notes and their evidence are historical; they do not define an active task or establish impossibility.

The runnable experiment code is preserved at [revision `59d0195`](https://github.com/kimjune01/feasibilitybench/tree/59d0195). Commands below require that historical checkout, or the exact source revision pinned by the relevant evidence file; they do not run against the current benchmark. Raw videos, traces and source archives remain in the local `results/` directories cited below.

Four controlled replays did not lift the disc clear of its pocket. Raising friction changed the response from slipping to tipping, but did not establish a usable grasp. Reducing contact offsets did not help this motion. The experiment does not establish a PhysX friction bug or prove the task impossible.

Each episode replayed the same 522 joint targets from the earlier `disc-v2` attempt, including its attempted lift. The recorded commands were fixed; a controller could not change its behavior between variants. The scene, robot, drive limits and timestep were held fixed except for the stated experimental change. These are diagnostic scenes, not benchmark runs or goldens.

| Variant | Change | Steps with both fingers contacting | Highest lowest-edge height above floor |
| --- | --- | ---: | ---: |
| Baseline | Dry disc 0.6, pads 0.5; effective friction 0.5 | 37 | Approximately 0 mm |
| High friction | Disc and pads both 2.0 | 36 | 0.195 mm |
| Small offset | Contact offsets 0.05 mm on disc, pocket, fingers and table | 36 | Approximately 0 mm |
| Oily | Disc friction 0.1 | 38 | Approximately 0 mm |

The pocket rim is 1 mm above the floor. **No variant's lowest disc vertex cleared that rim, even for one recorded control step.** Contact is counted bilaterally only when both right-hand fingers register force in the same physics-history sample, rather than different samples within a control step. This establishes simultaneous contact, not a stable opposing pinch on the bevel.

High friction raised the disc's bottom-face origin by 3.410 mm, but tilted it by 16.96 degrees. Its lowest edge rose only 0.195 mm. Measuring the origin alone would have mistaken tipping for a lift. The diagnostic now reports the lowest vertex transformed by the measured pose, and a regression test covers rotation about an edge.

The evidence points toward the grasp/contact geometry as the next thing to inspect: specifically where the fingertip corners meet the bevel or top face and whether pocket contact prevents a stable pinch. Friction affects the outcome, but simply increasing it did not solve the grasp. Contact points and tangential friction forces were not recorded in these runs; the per-link force histories contain normal forces. Other poses, friction settings, solver parameters and combinations remain untested.

## Evidence and reproduction

The [machine-readable comparison](../evidence/if42-friction-20261202.json) pins simulator source `ecdc1c1fe71006a05dd668016dc816c4f642fb96`, analysis source `4948f82`, and the common replay's SHA-256. Remote source files were checked against that commit; the external robot asset was checked against the local copy. Raw traces, 523-frame videos for each variant, authored materials, source snapshot, runtime inventory and shutdown records are retained in `results/if42-friction-20261202/`. All episodes completed without monitor rule violations; none completed the task. No model calls were made.

On a configured Isaac host, copy `scripts/diag_disc_pinch.py` in addition to the usual benchmark sync and provide a JSONL replay containing one 14-element `targets` array per control step:

```sh
/data/env_isaaclab/bin/python scripts/diag_disc_pinch.py --headless \
  --robot-usd vendor/yamlab-assets/yam.usd --replay replay.jsonl \
  --variant high-friction --output /data/results/IF42-high-friction-NEW
```

Variants are `baseline`, `high-friction`, `small-offset`, and `oily`. Each output directory must be new. Keep the same replay for every comparison. The script writes diagnostic summaries separately from benchmark scores, and canonical defaults remain unchanged.

## Follow-up: two grippers

The intended maneuver uses two coordinated grippers. The preceding four replays used only one gripper and therefore did not test that solution. The catalog and geometry-test description now distinguish the ideal friction calculation from a demonstrated grasp.

Six new candidates used both arms as opposing pincers: closed grippers approached opposite disc edges, applied gentle inward pressure, then rose together. Tilting the wrists outward avoided inter-arm hull overlap at the grasp pose. Two further orientations presented fingertip corners; the last two lowered the approach and reduced pressure. The original dry scene, friction, contact offsets, actuator limits and scorer were unchanged.

| Candidate | Pressure target per arm | Steps with both grippers contacting | Steps clear of pocket |
| --- | ---: | ---: | ---: |
| 25° outward tilt | 2 N | 184 | 0 |
| 35° outward tilt | 2 N | 429 | 0 |
| 35° tilt, 15° corner rotation | 2 N | 419 | 0 |
| 35° tilt, 25° corner rotation | 2 N | 429 | 0 |
| 25° tilt, approach 0.5 mm lower | 1 N | 263 | 0 |
| 35° tilt, approach 0.75 mm lower | 1.5 N | 435 | 0 |

**Both grippers genuinely contacted the disc, but none of these candidates lifted it.** The contacts came exclusively from the four finger bodies, not cameras or arm links. Each run ended after 870 control steps / 29 simulated seconds when the lowest disc vertex failed the pocket-clearance gate; no empty-hand carry was attempted. No monitor rule violations occurred. These are unsuccessful candidate trials, not benchmark scores or goldens, and do not exhaust two-gripper strategies such as independent jaw closure or a staged tip-and-grasp maneuver.

The new logging records contact positions and tangential friction forces as well as normal forces. Friction is acting: at step 510 of the 25° trial, the left hand exerted about 1.562 N downward normal force and 0.338 N upward friction; the right hand exerted 1.457 N downward and 0.198 N upward friction. Those contacts still pushed the disc into the floor. During lifting, some contacts moved onto the top face or disappeared. This narrows the problem to obtaining a stable edge grasp; it does not establish a simulator friction bug or prove the task impossible.

The [bimanual comparison](../evidence/if42-bimanual-20261202.json) pins each source revision. Raw evidence and a two-gripper screenshot are in `results/if42-bimanual-20261202/`. All six videos contain the expected 871 frames. Remote source snapshots were verified against their commits. The full suite passed at the first candidate revision (543 tests, six optional skips), and 68 relevant tests passed after the final approach changes. No model calls were made.

```sh
/data/env_isaaclab/bin/python scripts/diag_disc_bimanual.py --headless \
  --robot-usd vendor/yamlab-assets/yam.usd --tilt 25 --force 1 \
  --lower-by 0.0005 --output /data/results/IF42-two-grippers-NEW
```

Copy this diagnostic script in addition to the standard benchmark sync. `--roll` selects an optional corner rotation. The candidate generator lives in `bench/disc_bimanual.py`; it has not been promoted to a successful reference.

## Follow-up: tip with one hand, receive underneath with the other

Seven additional diagnostics tested a right-hand edge press and outward drag, followed by an open left gripper approaching the opposite raised edge. **None secured the disc or completed the task.** The dry scene, materials, collision offsets, drive limits and scorer were unchanged. These candidates are in `bench/disc_handoff.py`, separate from the canonical reference.

| Candidate | Result | Highest receiving edge above table | Maximum lowest-vertex penetration below table |
| --- | --- | ---: | ---: |
| Edge press, 4 N | Gap too brief for the original receiver | 4.314 mm | 1.826 mm |
| Edge press, 8 N | No receiving pose admitted | 2.663 mm | 1.525 mm |
| Receiver staged first, 4 N | Tipper approach blocked | Approximately 0 mm | 0.004 mm |
| Receiver staged first, 3 N | Tipper approach blocked | Approximately 0 mm | 0.004 mm |
| Tipper closed at home, 4 N | Receiver contacted the edge but missed the grasp | 6.953 mm | 4.106 mm |
| Shallower receiver, gradual closure, 4 N | Missed the grasp | 3.774 mm | 6.859 mm |
| Shallower receiver, gradual closure, 3 N | Missed the grasp | 3.590 mm | 6.733 mm |

The approach blockage exposed a controller error: commanding closure while approaching allowed the initially open tipping jaws to catch the staged receiver. Closing at home fixed that approach. The corrected trial reached the handoff and registered both grippers contacting in the same physics-history sample on 11 control steps. It never registered both receiving fingers contacting simultaneously. A shallower receiving orientation and slower closure also failed. None of the staged handoff candidates lifted the lowest disc vertex above the pocket rim. The two initial tipping-only trials briefly crossed rim height numerically, by at most 3.6 micrometres, without a receiving grasp or carry. No empty-hand carry was attempted.

**The apparent tipping progress is compromised by support penetration.** At the best receiving-edge frame (step 682 of `closed-force4`), one edge was 6.953 mm above the table while the lowest vertex was 2.633 mm below it. The shallower trials penetrated by up to 6.859 mm, exceeding the disc's 2.5 mm thickness. This is evidence of an unphysical contact response under these commands, not proof of a valid tip or of task impossibility. It does not identify the specific solver/collision cause. The next prerequisite is a controlled support-contact check under load, including loaded penetration, before tuning the handoff further or accepting an IF42 golden. The existing task monitor reported no rule violations despite this penetration; it is not a contact-fidelity validator.

The [handoff evidence](../evidence/if42-handoff-20261202.json) pins four simulator source revisions and hashes each trial's scene, traces, summary and video. Remote sources were verified against those commits and the local robot asset. All seven videos have exactly one initial frame plus one frame per control step. Raw evidence, source archives, runtime inventory, screenshots and shutdown records are in `results/if42-handoff-20261202/`. The final suite passed 554 tests with six optional skips. No model calls were made.

```sh
/data/env_isaaclab/bin/python scripts/diag_disc_handoff.py --headless \
  --robot-usd vendor/yamlab-assets/yam.usd --force 4 --edge-inset 0 \
  --output /data/results/IF42-handoff-NEW
```

Copy `scripts/diag_disc_handoff.py` explicitly alongside the standard sync. The current default stages a receiver, closes the tipper at home, chooses a feasible receiving angle close to the measured disc angle, then closes gradually. Its clearance gate uses sampled collision geometry; it does not certify the swept path or prevent support penetration. Diagnose using `hand-contacts.jsonl` and `states.jsonl`, rather than treating a raised edge or contact alone as success.
