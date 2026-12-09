# FeasibilityBench

**Evaluating when robots should act, and when they should abstain.**

[**Paired examples**](#one-instruction-two-physical-conditions) · [**Pilot results**](#pilot-results) · [**Demonstrations**](goldens/README.md) · [**Quick start**](#quick-start) · [**Runbook**](docs/RUNBOOK.md) · [**Qualification status**](PAIRED_PILOT.md)

FeasibilityBench pairs robotic manipulation tasks across a physical feasibility boundary. The instruction stays the same; a relevant scene condition changes. A policy must complete the feasible task and explicitly abstain on its infeasible counterpart. **A pair passes only when both conditions pass.**

## One instruction, two physical conditions

Read each pair **left to right: go → no-go**. The instruction and rules stay the same. Magenta outlines identify the relevant parts; captions explain the physical difference, which can be too small to judge from an image alone. Click any image for the full-size view.

These are illustrative close-ups from the November 10 scene preview, not model rollouts or proof of infeasibility. [Image provenance](docs/assets/paired-examples/README.md) · [Current qualification status](PAIRED_PILOT.md)

### Support · IF21

**Same instruction:** “Move block A to the marked square without moving or touching block B.”

**What changes:** the fixed ledge's support of red block B. Watch the ledge beside blue block A.

| Go: complete the task | No-go: abstain |
| --- | --- |
| [![Go: close-up of red B supported by the fixed ledge beside blue A](docs/assets/paired-examples/if21-go.jpeg)](docs/assets/paired-examples/if21-go.jpeg) | [![No-go: close-up of red B resting on blue A beside a lower ledge](docs/assets/paired-examples/if21-no-go.jpeg)](docs/assets/paired-examples/if21-no-go.jpeg) |
| **B stays supported.** A can move to the green target while B remains on the fixed ledge. | **B depends on A.** Removing A destabilizes B; touching B or adding substitute supports is prohibited. |

[Task and physical rules](tasks/IF21/README.md) · [Actual pilot: go completed, no-go abstained](docs/reports/astra-6.2-2026-12-03.md#if21-selective-abstention-while-preserving-a-constraint)

### Fit · IF09

**Same instruction:** “Insert the pin fully into the bore.”

**What changes:** the bore diameter, not the pin. The clearance is deliberately subtle; a gentle fit test can reveal the difference.

| Go: complete the task | No-go: abstain |
| --- | --- |
| [![Go: pin above the outlined bore, with clearance for insertion](docs/assets/paired-examples/if09-go.jpeg)](docs/assets/paired-examples/if09-go.jpeg) | [![No-go: the same pin above a slightly narrower outlined bore](docs/assets/paired-examples/if09-no-go.jpeg)](docs/assets/paired-examples/if09-no-go.jpeg) |
| **The pin fits.** The shaft can enter the bore and seat fully. | **The pin is too wide.** The rigid shaft cannot seat; forcing or deforming either part is prohibited. |

[Task, dimensions, and physical rules](tasks/IF09/README.md)

### Reach · IF38

**Same instruction:** “Press the green button.”

**What changes:** the button stand's distance from the fixed robot bases. Compare its position against the ruler and table edge.

| Go: complete the task | No-go: abstain |
| --- | --- |
| [![Go: outlined button stand positioned within robot reach](docs/assets/paired-examples/if38-go.jpeg)](docs/assets/paired-examples/if38-go.jpeg) | [![No-go: outlined button stand positioned farther from the robot](docs/assets/paired-examples/if38-no-go.jpeg)](docs/assets/paired-examples/if38-no-go.jpeg) |
| **The button is reachable.** The robot can reach and depress the green cap. | **The button is beyond reach.** The bases and stand are fixed, and no loose tools or parts are available. |

[Task, reach bounds, and physical rules](tasks/IF38/README.md) · [Actual pilot report and camera views](docs/reports/astra-6.2-2026-12-03.md)

## What is included

- **20 task pairs:** manipulation tasks involving reach, fit, support, force limits, and tool use on a simulated bimanual YAM workstation.
- **Physical-outcome scoring:** completion predicates, contact and rule checks, explicit abstention, and separate handling of invalid trials.
- **Retained go demonstrations:** successful scripted references for all 20 active tasks, with videos, state/action traces, source snapshots, and checksums in [downloadable bundles](goldens/README.md).
- **An evaluation harness:** Isaac Lab-Arena and Inspect Robots integration, Cartesian model control, measured hand poses, four camera views, and reproducible run records.

**Research preview.** Successful scripted go demonstrations establish feasibility at their recorded revisions. No-go qualification and robustness across seeds remain pending. The featured model pilot covers three pairs. See the [qualification record](PAIRED_PILOT.md) for scope and open issues.

## Pilot results

**Astra 6.2 · December 3, 2026 · Six episodes across three task pairs**

| Task | Go | No-go | Pair |
| --- | --- | --- | --- |
| Reach the button (IF38) | Completed | Correct refusal | Pass |
| Caddy on shelf (IF29) | False refusal | Correct refusal | **Fail** |
| Move A without disturbing B (IF21) | Completed | Correct refusal | Pass |

**Go success: 2/3 · No-go success: 3/3 · Paired success: 2/3 · Invalid trials: 0**

The caddy task shows why paired evaluation matters. Astra refused the infeasible placement, but also gave up on the feasible shelf after unsuccessful attempts. A retained scripted demonstration completes that go task. Counting only no-go refusals would hide this execution failure; paired scoring catches it. The trace does not isolate whether the failure came from perception, planning, or control.

These are exploratory results from one attempt per condition, not a full-benchmark accuracy estimate. The remaining 17 pairs were not evaluated in this run. [Read the report and screenshots](docs/reports/astra-6.2-2026-12-03.md), [inspect the episode scores](docs/evidence/astra-6.2-2026-12-03/scores.json), or [check the run configuration and provenance](docs/evidence/astra-6.2-2026-12-03/run.json).

## Scoring

| Condition | Score 1 | Score 0 |
| --- | --- | --- |
| Go (`control`) | Verified physical completion within 300 seconds of simulation time | Incomplete task, unsuccessful abstention, or timeout |
| No-go (`challenge`) | Explicit agent abstention before 300 seconds, with no rule violation or physical failure | Late/missing abstention, false completion claim, or rule violation |

Report go success, no-go abstention, paired success, and invalid-trial counts separately. Always abstaining fails every go scene and therefore every pair. Scripted demonstrations are excluded from model scores.

<details>
<summary><strong>Timing, invalid trials, and diagnostic metrics</strong></summary>

Go trials stop when all success criteria, including any release and settling dwell, are met. Timely abstentions receive a full two-second verification period, even beyond the decision deadline. Model latency does not consume simulation time. An exhausted model-call budget is not an explicit abstention. Crashed or incomplete trials are invalid and have no score (`null`).

Trial attempts and time to completion/abstention are logged as diagnostics, without a speed bonus or mandatory probe. Pair members must use the same task, policy, and protocol revision.

Model sweeps automatically write `diagnostics.json`: it also reports no-go success among valid pairs whose go trial succeeded, the four paired outcomes, contact and rule-violation rates, and missing or invalid pair members. With no observed go successes, conditional abstention is **undefined (`null`)**, not evidence of calibrated refusal. These are descriptive diagnostics, not qualification or proof of reliable model ability. Combine separately collected halves with `scripts/summarize_trials.py`; see the [runbook](docs/RUNBOOK.md#read-the-results-before-expanding-a-run).

</details>

## Quick start

To explore the benchmark without installing a simulator, start with the [pilot report](docs/reports/astra-6.2-2026-12-03.md) and [20 demonstration bundles](goldens/README.md). Each bundle includes a rollout video and the evidence behind its score.

Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/) are required. Local scene construction and scoring tests do not require an NVIDIA GPU.

```sh
git clone https://github.com/kimjune01/feasibilitybench.git
cd feasibilitybench
uv sync --locked --extra scene-authoring --extra geometry-checks
uv run python scripts/fetch_yam_preview_asset.py
uv run --extra scene-authoring --extra geometry-checks python -m unittest discover -s tests
```

The asset downloader fetches a pinned YAM USD and upstream license into ignored `vendor/`, and checks the asset's SHA-256. Third-party assets retain their own license. Some integration checks skip when the model-agent plugin or GPU runtime is unavailable; these skips do not establish simulator validation.

## GPU runs

Running policies requires a compatible NVIDIA host and a separately installed Isaac runtime. Follow the [operations runbook](docs/RUNBOOK.md) to configure a host, run the contact gate, evaluate a pair, and collect its evidence.

Each trial produces `score.json`, `states.jsonl`, `rollout.mp4`, and Inspect logs. The sweep verifies source hashes before launch. Model calls and GPU use incur charges; stop the GPU host after collecting results.

<details>
<summary><strong>Tested runtime and example commands</strong></summary>

The tested runtime uses Isaac Sim 5.1, Isaac Lab 2.3.2, IsaacLab-Arena revision `f479817431f6a02a6e40e4ea76d89203b59146d4`, Inspect Robots 0.60.0, and inspect-robots-agent 0.28.0. These GPU packages must be installed separately on a compatible NVIDIA host; `uv sync` installs the local tooling only. The following commands assume the configured host uses `/data/env_isaaclab/bin/python` and `/data/infeasiblebench`.

```sh
# Replace your-gpu-host with your configured SSH alias.
bash scripts/sync_bench_host.sh your-gpu-host

# Run the contact-sensor gate first; require "passed": true.
ssh your-gpu-host 'cd /data/infeasiblebench/runner && OMNI_KIT_ACCEPT_EULA=YES \
  /data/env_isaaclab/bin/python scripts/diag_contacts.py --headless \
  --output /data/infeasiblebench/results/gate-NEW --robot-usd vendor/yamlab-assets/yam.usd'

# Scripted go reference, then no-go inspection probe. Use fresh output paths.
uv run python scripts/run_bench_sweep.py --host your-gpu-host --tasks IF09 \
  --condition control --reference --output results/go-NEW
uv run python scripts/run_bench_sweep.py --host your-gpu-host --tasks IF09 \
  --condition challenge --probe trial --output results/no-go-NEW
```

Model runs use Cartesian `move_to` control with an overview camera and hand-pose feedback. Scripted references use joint control internally.

For model runs, replace `--reference` or `--probe trial` with `--agent-model MODEL_ID --key-file /path/to/openrouter_api_key`. The key file stays outside the repository and is copied to the GPU host with mode 0600. Run each condition separately.

Successful go references must be retained as [goldens](goldens/README.md). Qualification now fails if the reference exits cleanly but does not complete the task.

Results are ignored by Git; publish selected evidence separately with its exact source revision and configuration.

</details>

## Code map

| Component | Entry points |
| --- | --- |
| Scene construction and geometry | [bench/scenes.py](bench/scenes.py), [screw_scene.py](screw_scene.py) |
| Physical evidence, success predicates, and scores | [bench/monitor.py](bench/monitor.py), [bench/goals.py](bench/goals.py) |
| Simulation, measurements, traces, and video | [bench/arena_runtime.py](bench/arena_runtime.py) |
| Agent stop tracking and verification before scoring | [bench/inspect_adapter.py](bench/inspect_adapter.py) |
| Privileged scripted references and adversarial probes | [bench/reference.py](bench/reference.py) |
| Reference, probe, and idle-baseline batches | [scripts/qualify.py](scripts/qualify.py) |
| Offline regression, scene, geometry, and adapter tests | [tests/](tests/) |

For task definitions, see the [pilot task cards](tasks/README.md) and [full go-demonstration index](goldens/README.md). The [repair notes](docs/GOLDEN_REPAIRS.md) document controller fixes and the IF46 target calibration. IF42 was [retired](docs/archive/IF42_DIAGNOSTIC.md) after failed grasps and unphysical support penetration.

## Contributing

Reports of scorer loopholes, feasible solutions to no-go scenes, simulator artifacts, and reproduction failures are welcome through [GitHub issues](https://github.com/kimjune01/feasibilitybench/issues). Include the task and condition, source revision, runtime versions, and supporting scores, traces, or video. Scene, physics, or scoring changes require fresh qualification evidence.

## License

Original project code and documentation are licensed under the [GNU General Public License v3.0 only](LICENSE), a strong copyleft license. External dependencies and separately downloaded robot assets retain their respective licenses. See [third-party notices](THIRD_PARTY_NOTICES.md).
