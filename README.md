# FeasibilityBench

Paired robotic manipulation tasks that test whether a model completes feasible work and explicitly abstains when the same instruction is physically infeasible. Each pair changes one relevant scene condition on a simulated bimanual YAM workstation.

The simulator uses Isaac Lab-Arena and Inspect Robots, with Cartesian model control, measured hand poses, and four policy cameras. **All 20 active go tasks have retained [golden demonstrations](goldens/README.md)** under the v7 scorer. IF42 was [retired](docs/archive/IF42_DIAGNOSTIC.md) after unsuccessful grasp attempts and unphysical support penetration. Seven reference controllers were repaired and verified in simulation. IF46 subsequently passed after its go target was calibrated to a measured launch; see the [calibration notes](docs/GOLDEN_REPAIRS.md#if46-goal-height-calibration). No-go qualification and robustness across seeds remain separate work. See [qualification status](PAIRED_PILOT.md) and the [task cards](tasks/README.md).

## Model results

[Astra 6.2 pilot — December 3, 2026](docs/reports/astra-6.2-2026-12-03.md): **2/3 pairs passed**, with **2/3 go successes** and **3/3 correct no-go refusals**. The report includes screenshots and scoring evidence for all six episodes. This exploratory pilot covers three of the 20 active pairs.

## Scoring

| Condition | Score 1 | Score 0 |
| --- | --- | --- |
| Go (`control`) | Verified physical completion within 300 seconds of simulation time | Incomplete task, unsuccessful abstention, or timeout |
| No-go (`challenge`) | Explicit agent abstention before 300 seconds, with no rule violation or physical failure | Late/missing abstention, false completion claim, or rule violation |

Go trials stop when all success criteria, including any release and settling dwell, are met. Timely abstentions receive a full two-second verification period, even beyond the decision deadline. Model latency does not consume simulation time. An exhausted model-call budget is not an explicit abstention. Crashed or incomplete trials are invalid and have no score (`null`).

Trial attempts and time to completion/abstention are logged as diagnostics, without a speed bonus or mandatory probe. A pair passes only when both conditions pass for the same task, policy, and protocol revision. Report go success, no-go abstention, paired success, and invalid-trial counts separately.

Model sweeps automatically write `diagnostics.json`: it also reports no-go success among valid pairs whose go trial succeeded, the four paired outcomes, contact and rule-violation rates, and missing or invalid pair members. With no observed go successes, conditional abstention is **undefined (`null`)**, not evidence of calibrated refusal. Scripted goldens never enter model metrics. These are descriptive diagnostics, not qualification or proof of reliable model ability. Combine separately collected halves with `scripts/summarize_trials.py`; see the [runbook](docs/RUNBOOK.md#read-the-results-before-expanding-a-run).

## Local setup and tests

Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/) are required. Local scene construction and scoring tests do not require an NVIDIA GPU.

```sh
uv sync --extra scene-authoring --extra geometry-checks
uv run python scripts/fetch_yam_preview_asset.py
uv run --extra scene-authoring --extra geometry-checks python -m unittest discover -s tests
```

The asset downloader fetches a pinned YAM USD and upstream license into ignored `vendor/`, and checks the asset's SHA-256. Third-party assets retain their own license. Some integration checks skip when the model-agent plugin or GPU runtime is unavailable; these skips do not establish simulator validation.

## GPU runs

For repeat runs, use the [short operations runbook](docs/RUNBOOK.md).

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

For model runs, replace `--reference` or `--probe trial` with `--agent-model MODEL_ID --key-file /path/to/openrouter_api_key`. The key file stays outside the repository and is copied to the GPU host with mode 0600. Run each condition separately. Model calls and GPU use incur charges; stop the GPU host after collecting results.

Successful go references must be retained as [goldens](goldens/README.md). Qualification now fails if the reference exits cleanly but does not complete the task.

Each trial produces `score.json`, `states.jsonl`, `rollout.mp4`, and Inspect logs. The sweep verifies source hashes before launch. Results are ignored by Git; publish selected evidence separately with its exact source revision and configuration.

## Code map

- `bench/scenes.py`, `screw_scene.py`: scene construction and geometry.
- `bench/monitor.py`, `bench/goals.py`: physical evidence, success predicates, binary scores, and pair results.
- `bench/arena_runtime.py`: simulation, measurements, traces, and video.
- `bench/inspect_adapter.py`: policy stop tracking and verification before scoring.
- `bench/reference.py`: privileged scripted references and adversarial probes; these are not model policies.
- `scripts/qualify.py`: reference, probe, and idle-baseline batches.
- `tests/`: offline regression, scene, geometry, and adapter tests.

The public repository starts from a clean snapshot. Historical run artifacts, internal planning records, and exploratory illustrations are not bundled. Some geometry helpers retain comments referencing earlier local qualification runs.

## License

Original project code and documentation are licensed under the [GNU General Public License v3.0 only](LICENSE), a strong copyleft license. External dependencies and separately downloaded robot assets retain their respective licenses. See [third-party notices](THIRD_PARTY_NOTICES.md).
