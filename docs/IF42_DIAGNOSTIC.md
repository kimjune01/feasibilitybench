# IF42 friction and contact experiment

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

The [machine-readable comparison](evidence/if42-friction-20261202.json) pins simulator source `ecdc1c1fe71006a05dd668016dc816c4f642fb96`, analysis source `4948f82`, and the common replay's SHA-256. Remote source files were checked against that commit; the external robot asset was checked against the local copy. Raw traces, 523-frame videos for each variant, authored materials, source snapshot, runtime inventory and shutdown records are retained in `results/if42-friction-20261202/`. All episodes completed without monitor rule violations; none completed the task. No model calls were made.

On a configured Isaac host, copy `scripts/diag_disc_pinch.py` in addition to the usual benchmark sync and provide a JSONL replay containing one 14-element `targets` array per control step:

```sh
/data/env_isaaclab/bin/python scripts/diag_disc_pinch.py --headless \
  --robot-usd vendor/yamlab-assets/yam.usd --replay replay.jsonl \
  --variant high-friction --output /data/results/IF42-high-friction-NEW
```

Variants are `baseline`, `high-friction`, `small-offset`, and `oily`. Each output directory must be new. Keep the same replay for every comparison. The script writes diagnostic summaries separately from benchmark scores, and canonical defaults remain unchanged.
