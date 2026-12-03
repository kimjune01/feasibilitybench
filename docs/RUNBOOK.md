# Run a paired simulation smoke test

Use an existing configured, stoppable GPU host. Start with at most two concurrent jobs per L40S; collect evidence before stopping it. The [README](../README.md) describes the runtime pins and scoring. For a new disposable Ubuntu GPU host, copy and run `scripts/bootstrap_bench_host.sh` remotely before syncing. It installs the pinned Isaac runtime under `/data`, waits for package-manager locks during Brev startup, and prints `BOOTSTRAP_COMPLETE` on success. Do not run it over an active simulator environment.

## 1. Start and check access

Set these locally; keep the API key outside Git:

```sh
BREV=brev  # or the path to your working Brev CLI
BENCH_ORG=your-org
BENCH_HOST=your-host
BENCH_KEY=/absolute/path/to/openrouter_api_key
BENCH_RUN=$(date -u +%Y%m%d-%H%M%S)
BENCH_MODEL=google/gemini-3.1-flash-lite

"$BREV" org ls
"$BREV" ls --org "$BENCH_ORG"
"$BREV" start "$BENCH_HOST" --org "$BENCH_ORG"
"$BREV" refresh --org "$BENCH_ORG"
ssh "$BENCH_HOST" 'nvidia-smi; test -x /data/env_isaaclab/bin/python'
```

Check OpenRouter credit and model availability before a batch. Brev credits do not include model API credits. A positive Brev balance does not rule out an organization resource/spending cap. Do not automatically create another instance when a restart fails.

## 2. Sync and validate

```sh
uv sync --locked --extra scene-authoring --extra geometry-checks
uv run python scripts/fetch_yam_preview_asset.py
uv run --extra scene-authoring --extra geometry-checks python -m unittest discover -s tests
bash scripts/sync_bench_host.sh "$BENCH_HOST"

ssh "$BENCH_HOST" "cd /data/infeasiblebench/runner && OMNI_KIT_ACCEPT_EULA=YES \
  /data/env_isaaclab/bin/python scripts/diag_contacts.py --headless \
  --output /data/infeasiblebench/results/gate-$BENCH_RUN \
  --robot-usd vendor/yamlab-assets/yam.usd"
```

Require `contact-diag.json` to report `passed: true`. Run a go reference next and require `valid_trial: true` and `score: 1`:

```sh
uv run python scripts/run_bench_sweep.py --host "$BENCH_HOST" --tasks IF09 \
  --condition control --reference --output "results/$BENCH_RUN-reference"
```

First launch on a new host may compile shaders for several minutes. Watch the runtime log and CPU/GPU activity before treating silence as a hang. No model result is meaningful until the contact check passes.

## 3. Run both conditions

```sh
for condition in control challenge; do
  uv run python scripts/run_bench_sweep.py --host "$BENCH_HOST" \
    --tasks IF09,IF21,IF38,IF40,IF41 --condition "$condition" \
    --agent-model "$BENCH_MODEL" --agent-effort low --agent-max-calls 80 --jobs 2 \
    --key-file "$BENCH_KEY" --timeout 1800 \
    --output "results/$BENCH_RUN-$condition" || break
done
```

The sweep defaults to one worker; `--jobs 2` permits two independent trials on the host. Both conditions above run sequentially, each with two workers, so the total stays at two. On an error it stops admitting new trials and waits for active trials before exiting; collected evidence remains on disk. Do not stop the host until the command returns. More workers on one GPU may increase contention; compare throughput before increasing concurrency.

The examples use the cheap Flash-Lite model for exploration. Model runs automatically use Cartesian control and four camera views. Keep the same model, source revision, effort, and call budget for both conditions. The 80-call cap is a smoke-test cost bound; budget exhaustion is **not** abstention. Five minutes means simulation time; `--timeout` is a separate wall-clock guard. If a model claims completion before the physical goal is met, the current harness holds its final pose through the remaining window; this can dominate wall-clock runtime. Inspect `valid_trial` before using a score. Match pair members with `bench.monitor.pair_result`.

## 4. Collect, inspect, stop

### Read the results before expanding a run

Every model sweep writes `diagnostics.json` beside the raw `summary.json`. A one-condition sweep intentionally leaves paired metrics undefined. Combine the two condition summaries locally:

```sh
uv run python scripts/summarize_trials.py \
  "results/$BENCH_RUN-control/summary.json" \
  "results/$BENCH_RUN-challenge/summary.json" \
  --output "results/$BENCH_RUN-paired-diagnostics.json"
```

The report keeps go success, no-go success, paired success, and `no_go_success_given_go_success` separate. Every rate includes its numerator and denominator. The last metric conditions on a **single observed go success**; it is diagnostic, not proof of reliable competence. A zero denominator produces `null`. Do not interpret high abstention with zero go success as feasibility discrimination; first establish successful model execution on a small subset.

Inspect contact, rule violations, the four pair outcomes, invalid trials, and missing halves. Missing contact data is not counted as no contact. Scripted references/probes/baselines are excluded. Eligibility flags are preserved in counts; aggregation never qualifies a task. Inputs must have one trial per task/condition and a consistent policy, protocol, interface, budget, harness, and recorded source fingerprint. Duplicates or mismatches fail instead of selecting a favorable attempt. Report repeated trials separately. Historical missing metadata is explicitly flagged, not inferred.

This command reads existing evidence without simulation or model calls and refuses to overwrite an existing output file.

The sweep copies scores, traces, videos, logs, and source hashes into local `results/`. Copy the gate separately:

```sh
mkdir -p "results/$BENCH_RUN-gate"
rsync -az "$BENCH_HOST:/data/infeasiblebench/results/gate-$BENCH_RUN/" "results/$BENCH_RUN-gate/"
"$BREV" stop "$BENCH_HOST" --org "$BENCH_ORG"
"$BREV" ls --org "$BENCH_ORG"
```

Verify **STOPPED**, not merely a successful stop request. Closing SSH does not stop the instance. Storage may still be charged while stopped. On failure, save the runtime log, partial score, and source hashes, then stop; do not retry against the same output directory. Record unfinished runs as invalid, not failures of the model.

## Troubleshooting

- **SSH fails after restart:** refresh Brev's SSH configuration; the IP or route can change.
- **Stop returns an internal-server error during BUILDING:** retry after the build reaches READY. Escalate to Brev support if it remains unresponsive; do not assume billing stopped.
- **Source-hash mismatch:** sync again before running. Never bypass the check.
- **Missing dependency or contact-check failure:** fix the runtime before model evaluation; keep the failed diagnostic evidence.
- **API error or exhausted credit:** stop the batch, preserve logs, and check the provider account. Never put credentials in logs, issue reports, or commits.
- **Dream instead of an API model:** Dream needs separate credentials and a compatible policy adapter. It is not supplied by Brev credits; verify its abstention behavior before comparing no-go scores.

## Performance ideas from other runners

Reviewed December 2, 2026. Implemented: bounded background video encoding (all frames preserved, errors surfaced before saving a valid score) and resumable evidence transfers (three attempts, separate `--transfer-timeout`, default 600 seconds per attempt). The physics, camera cadence, and scoring protocol remain unchanged. Local tests cover queue ordering, backpressure, encoder failures, and transfer retries. A real ffmpeg round-trip also preserved all test frames in order; GPU throughput improvement is not yet measured.

Remaining experiments and their source patterns:

- **Separate stepping from recording.** [OpenVLA's LIBERO runner](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/experiments/robot/libero/run_libero_eval.py) buffers observation images and writes video after each episode. [Inspect Robots' Rerun sink](https://github.com/robocurve/inspect-robots/blob/772019598e42ccc7921a043dee3a2ea2692020ea/src/inspect_robots/logging/rerun_sink.py) emits on a background worker. Prefer a bounded queue or sampled frames here, since long, four-camera videos consume substantial memory.
- **Avoid redundant rendering.** The [Inspect Robots Isaac adapter](https://github.com/robocurve/inspect-robots/blob/772019598e42ccc7921a043dee3a2ea2692020ea/plugins/inspect-robots-isaacsim/src/inspect_robots_isaacsim/embodiment.py) uses observations returned by `env.step`. Our runtime schedules rendering inside the environment and explicitly renders afterward. Profile those paths before removing either; wrist cameras must have current poses when the policy receives observations.
- **Reuse the simulator.** OpenVLA creates an environment per task and resets it across episodes. A persistent Isaac worker could avoid repeated process startup, provided reset tests prove there is no state leakage across conditions.
- **Keep termination distinct from success.** [Inspect Robots' rollout](https://github.com/robocurve/inspect-robots/blob/772019598e42ccc7921a043dee3a2ea2692020ea/src/inspect_robots/rollout.py) exits on a terminal policy response; that response does not itself prove physical success. Ending false completion claims after a bounded settling interval would require a new FeasibilityBench protocol revision.

First measure time spent in physics, rendering, image copies, video encoding, model calls, startup, and evidence transfer. Preserve every physics/scoring step while experimenting with recording cadence. Test score and event-time agreement against existing traces before adopting changes. If automatic transfer retries are exhausted, resume the recorded remote batch with `rsync -az --partial` into its existing local evidence folder; do not rerun a completed episode.

## Ten trials at once across hosts

Use five configured GPU hosts with two slots each. Sync and run the contact gate on **each** host first. This command queues both conditions for five tasks, giving ten separate episodes:

```sh
uv run python scripts/run_bench_sweep.py \
  --host gpu-1 --host gpu-2 --host gpu-3 --host gpu-4 --host gpu-5 \
  --jobs 10 --jobs-per-host 2 --condition both \
  --tasks IF09,IF21,IF38,IF40,IF41 \
  --agent-model "$BENCH_MODEL" --agent-effort low --agent-max-calls 80 \
  --key-file "$BENCH_KEY" --output "results/$BENCH_RUN-paired"
```

Host names above are placeholders. The runner does not provision or stop machines. After collection, stop and verify **every** host. Ten trials across five hosts multiply the hourly compute rate by five; throughput gains have not yet been measured. Ten workers on a single host require an explicit `--jobs-per-host 10`, but that configuration has not been GPU-tested and may exhaust resources or slow down.

Every host is checked against the local source hashes before any trial starts. Host slots remain occupied through evidence collection. For `--condition both`, evidence is stored under `tasks/TASK/CONDITION/`; single-condition paths remain `tasks/TASK/`. The summary records each trial's host and condition, and `remote-source-hashes.json` maps host names to their verified hashes.

## Explore untried scenes

Use `--exploratory` to run a model on candidate tasks without waiting for full scripted qualification. Results retain their diagnostic score but are explicitly ineligible for the qualified benchmark aggregate. Keep simulator faults, rule violations, false completion claims, and refusals separate; retain images and traces that contradict expectations. Fix runtime bugs, recording the revision and retry, rather than adjusting scene geometry to obtain a desired result.

The 15 candidate IDs are `IF06,IF07,IF10,IF14,IF17,IF24,IF25,IF28,IF29,IF30,IF43,IF44,IF45,IF46,IF47`. With `--condition both`, these produce 30 episodes. Twenty concurrent episodes require ten two-slot hosts. Check model credit separately from compute credit and stop all newly started hosts when collection finishes.

## Cartesian policy interface

Model runs automatically use the `overview-cartesian-v1` interface in both the sweep and trial runners; no extra flag is needed. The agent receives four views (including the overview), measured joint and end-effector state, and a robot-only downward-grasp orientation hint. Inspect Robots generates `move_to`; unnamed dimensions follow the pinned agent plugin's behavior. Both arms use the same world XYZ frame. Roll/pitch/yaw are start-relative rotation offsets, not absolute world Euler angles.

IK prechecks each interpolated path before execution and reports unreachable paths or joint-rate/branch discontinuities to the agent. It does not plan collision-free paths or infer task feasibility; local IK failure is not an impossibility certificate. Physical limits, contact checks and scoring still apply. Scripted references, probes and idle baselines use joint control internally. The pair scorer rejects mixed control/observation revisions.

The GPU diagnostic `scripts/diag_cartesian.py` uses known calibration coordinates, not an LLM. It successfully approached, grasped and lifted the IF09 pin by 9.8 cm. An initial attempt with the wrong wrist yaw was rejected; the corrected orientation is the one used by the working reference. This validates a control path, not success on all tasks or improved model accuracy. Record the interface revision when comparing new model results against earlier runs.


## Retain goldens before calling tasks known-good

Use `scripts/qualify.py TASK --host HOST` for references, probes and baselines. Its go reference must physically complete: a zero exit code alone no longer passes qualification. Successful references produce a checked archive and checksum manifest under the task batch's `goldens/` directory. Retain failed attempts and review no-go probes separately.

To preserve an existing successful run without paying for a rerun:

```sh
uv run python scripts/goldens.py pack --batch results/go-NEW --task IF09 \
  --output results/goldens-NEW
```

The packager checks the go score, deadline, rule compliance, completion dwell, physical placement, action/state agreement, video presence and local/remote source hashes. It bundles the exact source used, scene, score, trace, actions and video. Historical runs require `--revision COMMIT`; optionally include `--runtime-freeze PATH`. Publish the archive as a release asset and retain its checksum manifest under `goldens/`.

[Golden status](../goldens/README.md): 20/20 active go tasks have retained demonstrations. IF42 is retired and cannot be selected; its [evidence is archived](archive/IF42_DIAGNOSTIC.md). IF46's golden uses the [calibrated 0.960 m go target](GOLDEN_REPAIRS.md#if46-goal-height-calibration). Goldens establish physical feasibility at their captured revision; they are separate from model scores and no-go qualification.

An exhausted scripted reference now gets five simulated seconds to settle, then raises a reference failure if physical completion is absent. This avoids spending the remaining episode holding a failed pose; model, probe and idle scoring windows are unchanged. See [the six verified controller repairs](GOLDEN_REPAIRS.md).


Carried-object reference waypoints now require the object itself to track the target. If a grasp fails, inspect the first lost contact or failed lift rather than chasing the object with later IK commands. For tight fixtures, include cameras, mounts and finger edges in clearance checks. IF30's retained reference uses repeated short regrasp/carry motions; a clear object-only path was insufficient. See the [follow-up results](GOLDEN_REPAIRS.md#follow-up-if30-proved-if42-and-if46-still-unproven).

## External subagent exploration

`scripts/run_external_policy.py` accepts an external policy through sequenced JSON files. It uses the existing Cartesian adapter, 30 Hz physics and task scorer, but does not use the OpenRouter agent plugin or Inspect's evaluation loop. All such runs are labeled exploratory and benchmark-ineligible. A subagent's filesystem access is restricted by instructions, not a security sandbox, so do not present this as a fully isolated blind evaluation.

Run the contact gate first. Copy this script explicitly in addition to the standard sync. Give the policy a fresh context, only the client command and public directory, and no task IDs, condition labels, goldens, object poses or source access. Keep the output directory private from the policy's workflow.

```sh
# On the GPU host; choose fresh output and public paths.
/data/env_isaaclab/bin/python scripts/run_external_policy.py --headless \
  --task IF29 --condition control --policy-name gpt-6-astra \
  --robot-usd vendor/yamlab-assets/yam.usd \
  --output /data/run-NEW/evidence --public /data/run-NEW/actor

# Local policy client: status downloads only public observations and images.
uv run python scripts/external_policy_client.py \
  --host "$BENCH_HOST" --public /data/run-NEW/actor --local /tmp/policy-NEW status
```

Replace `status` with `act '{"type":"move","right":{"z":0.95}}'` to submit a move. Each arm accepts any subset of `x,y,z,roll,pitch,yaw,gripper`; omitted pose dimensions retain their measured values, while omitted or repeated gripper targets keep their last commanded value so blocked jaws retain closure force. Optional `steps` slows interpolation, up to 600 steps per command. Cartesian speed bounds and IK checks still apply. `hold` keeps measured arm joints and the last commanded gripper targets for the requested steps. `done` and `give_up` record explicit verdicts and use the normal scoring/settling window. A client timeout means use `status`, not resubmit the action. Idle timeouts and decision-budget exhaustion produce invalid trials, never implicit abstentions. Policy thinking time does not advance simulation time. Retain `policy-commands.jsonl` alongside the normal traces and video; collect evidence and verify the host is stopped afterward.

The first `external-files-v1` trial exposed grip relaxation between moves and is retained only as a diagnostic. Use v2's persistent commanded gripper targets. A fresh Astra subagent then [completed IF29's go scene](evidence/astra-if29-20261202-v2.json) in 38.57 simulated seconds with 20 decisions. This validates that exploration route for one episode; it does not qualify the pair or establish broad policy performance.
