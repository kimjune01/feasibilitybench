# Go goldens

A task is **demonstrated feasible** only when a retained simulator run completes its canonical go scene within 300 simulated seconds, under the normal physical rules and success monitor. A reference script existing, a clean simulator exit, an IK solution, or a partial grasp is insufficient.

| Task | Retained go evidence |
| --- | --- |
| IF09 — pin insertion | **Passed: 512 steps / 17.07 s**, released and settled for 30 steps |
| IF21 — supporting block | Pending |
| IF38 — button reach | Pending |
| IF40 — coin insertion | Pending |
| IF41 — ratchet leverage | Pending |
| Sixteen candidate tasks | Pending |

[Download IF09's golden bundle](https://github.com/kimjune01/feasibilitybench/releases/download/goldens-v7-20261202/IF09.tar.gz) · [Checksum manifest](IF09.json)

The IF09 bundle preserves the previously collected December 2 reference; no rerun or model spending was needed. It contains the video, per-step actions and object states, scene USD and specification, binary score, package inventory, source hashes checked on the GPU host, and the exact benchmark source snapshot from commit `d32cf2c`. It demonstrates the v7 scoring task at that source revision. The scene specification's older v5 label is retained verbatim; it names the scene revision, not the scoring revision.

These are privileged scripted demonstrations. They establish that the physical task can be done, not that a particular model or the Cartesian interface can solve it. A go golden does not establish no-go impossibility, pair qualification, or robustness across seeds. Changing geometry, physics, scoring, or the robot requires new evidence before carrying the claim forward.

## Verify and create

```sh
# Verify a downloaded archive against the manifest tracked in this repository.
uv run python scripts/goldens.py verify IF09.tar.gz goldens/IF09.json

# Package an existing successful reference; does not run a simulator.
uv run python scripts/goldens.py pack --batch results/go-NEW --task IF09 \
  --output results/goldens-NEW
```

For a historical run, pass `--revision COMMIT` matching its source hashes. Use `--runtime-freeze PATH` to include the package inventory captured on its host. An unmatched source snapshot is rejected; current source is never substituted for historical evidence.

`scripts/qualify.py` automatically validates and packages successful references under each qualification batch's `goldens/` directory, and fails if a reference did not physically complete. Other probes and idle baselines still need review. Publish selected bundles as release assets and track their manifests here; keep bulk evidence out of Git. Preserve failed attempts separately.
