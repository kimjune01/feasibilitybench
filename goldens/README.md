# Go goldens

**20 of 21 implemented go tasks have retained successful simulator demonstrations.** A golden requires canonical-scene completion within 300 simulated seconds, under the normal physical rules and success monitor. Script existence, a clean process exit, an IK solution, or a partial grasp is insufficient.

| Task | Retained go evidence |
| --- | --- |
| IF06 — Hinged linkage around a corner | **Passed: 56.20 s / 1686 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF06.tar.gz), [manifest](IF06.json) |
| IF07 — Ball in a lidded box | **Passed: 29.00 s / 870 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF07.tar.gz), [manifest](IF07.json) |
| IF09 — Oversized pin | **Passed: 17.07 s / 512 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF09.tar.gz), [manifest](IF09.json) |
| IF10 — Cover over a fixed part | **Passed: 17.53 s / 526 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF10.tar.gz), [manifest](IF10.json) |
| IF14 — Retaining clip on a pin | **Passed: 26.10 s / 783 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF14.tar.gz), [manifest](IF14.json) |
| IF17 — Captive ring | **Passed: 18.20 s / 546 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF17.tar.gz), [manifest](IF17.json) |
| IF21 — Letter-block support | **Passed: 22.00 s / 660 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF21.tar.gz), [manifest](IF21.json) |
| IF24 — Tapered barrel in a holder | **Passed: 23.00 s / 690 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF24.tar.gz), [manifest](IF24.json) |
| IF25 — Heavy box onto a crate | **Passed: 32.63 s / 979 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF25.tar.gz), [manifest](IF25.json) |
| IF28 — Peg in a well | **Passed: 30.03 s / 901 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF28.tar.gz), [manifest](IF28.json) |
| IF29 — Caddy on a wall shelf | **Passed: 17.60 s / 528 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF29.tar.gz), [manifest](IF29.json) |
| IF30 — Rod into a tube by a wall | **Passed: 147.87 s / 4436 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r3/IF30.tar.gz), [manifest](IF30.json) |
| IF38 — Absolute button reach | **Passed: 2.33 s / 70 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF38.tar.gz), [manifest](IF38.json) |
| IF40 — Coin through the lid | **Passed: 14.60 s / 438 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF40.tar.gz), [manifest](IF40.json) |
| IF41 — Ratchet on a stiff nut | **Passed: 20.80 s / 624 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF41.tar.gz), [manifest](IF41.json) |
| IF42 — Disc in a pocket | Unproven — Grasp retries, four friction/contact replays and [six two-gripper candidates](../docs/IF42_DIAGNOSTIC.md#follow-up-two-grippers) produced no lift clear of the pocket. |
| IF43 — Three buttons at once | **Passed: 6.40 s / 192 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF43.tar.gz), [manifest](IF43.json) |
| IF44 — Two buttons in a box | **Passed: 5.23 s / 157 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF44.tar.gz), [manifest](IF44.json) |
| IF45 — Lights Out | **Passed: 13.17 s / 395 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF45.tar.gz), [manifest](IF45.json) |
| IF46 — Seesaw high striker | **Passed: 3.07 s / 92 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r4/IF46.tar.gz), [manifest](IF46.json). Calibrated 0.960 m go target. |
| IF47 — Spring-return dial | **Passed: 12.40 s / 372 steps** — [bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202-r2/IF47.tar.gz), [manifest](IF47.json) |

IF09 reuses its earlier December 2 success. The remaining 20 references were attempted once on the original source; six controller repairs were then tested on only the affected tasks. All six retries succeeded. A further 14 reference episodes targeted the three unproven tasks: IF30 succeeded after regrasping around a camera/wall collision. IF46 then passed one further episode after its go target was lowered to 0.960 m. IF42 remains unproven; all failed attempts remain locally available. No model calls were made.

The [repair notes](../docs/GOLDEN_REPAIRS.md) record the observed failures, source inspiration, tests and successful retries. The controller repairs preserved task geometry, robot physics, force limits and success criteria. The subsequent [IF46 calibration](../docs/GOLDEN_REPAIRS.md#if46-goal-height-calibration) intentionally lowers its go bell and shortens the tube; the no-go scene and scoring tolerance are unchanged. Its trace demonstrates the scored height crossing, not a measured bell impact. Reference motion was slowed through difficult carries and tight clearances; IF30 also changes grasp between short insertion carries.

Every bundle contains the video, per-step actions and object states, scene USD and specification, binary score, verified source hashes, exact benchmark source snapshot, and GPL license. Baseline, IF30 and IF46 bundles also include their captured runtime package inventory. Each video's frame count was checked against the state trace (one initial frame plus one per control step). The manifest pins the source revision and SHA-256 of every file and the archive. The original scene specification's v5 label is retained verbatim; the score uses v7.

These privileged scripted demonstrations establish physical feasibility at their captured revisions, not model performance, no-go impossibility, pair qualification, or robustness across seeds. Changing geometry, physics, scoring, or the robot requires new evidence before carrying the claim forward.

## Verify and create

```sh
# Verify a downloaded archive against this repository's manifest.
uv run python scripts/goldens.py verify IF09.tar.gz goldens/IF09.json

# Package an existing successful reference without rerunning the simulator.
uv run python scripts/goldens.py pack --batch results/go-NEW --task IF09 \
  --output results/goldens-NEW
```

For historical evidence, pass `--revision COMMIT` matching its source hashes. Optionally include a package inventory captured on that host with `--runtime-freeze PATH`. Unmatched source snapshots are rejected.

`scripts/qualify.py` automatically validates and packages successful references. An exhausted reference gets five simulated seconds to settle, then fails if physical completion is absent; model and probe scoring retain their full verification windows. Other probes and idle baselines still require review. Keep bulk evidence in release assets and retain checksum manifests here.
