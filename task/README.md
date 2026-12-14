# Task CLI 参考

For the procedure and container inputs, see the [GigaBrain 0.7 runbook](../recipes/giga-brain07/README.md).

`scripts/run.sh prepare --task TASK --output NEW_RUN` validates a train task, executes BASE, and publishes a freeze.
`preflight` performs the same validation without training or output writes. `verify --frozen RUN` checks a published freeze and its live input identities.
`scripts/run.sh target --frozen RUN --binding BINDING --output NEW_EVIDENCE` runs the trusted TARGET collector on the bound GPU allocation and publishes protected `official_target` evidence.
Success exits 0. Invalid, unbound, failed, incomplete, or changed inputs exit 2 with `BLOCKED` on stderr.
Use [Workflow](../goal/workflow/README.md) for orchestration. Task owns preflight, BASE preparation, freeze verification and TARGET collection.

The CLI requires Python 3.10 or newer and the dependencies in `requirements.txt`.
Local task fixtures require `evidence_kind: local_fixture` and `--allow-fixture`.
Their freeze and GOAL retain that label. A fixture result is not evidence of a real BASE run or formal acceptance.
`official_target` evidence is produced only by `target` from an `official_base` v2 freeze with a positive GPU budget.
The Task result itself has `formal_acceptance: false`; only the Judge can publish a formal receipt after reading the protected evidence.

## Contract fields

`task/schema.py` defines string versions `"1"` and `"2"`. Unknown fields and duplicate YAML keys are rejected.
`training` normalizes to `train`. The frozen stages are `adaptation` and `precision`.
The unique required checks are `functional`, `data`, `numerics`, `integrity`, and `final_contract`.
The current CLI supports `train` and `training`. Other scopes are not exposed by this CLI.

| Field | Meaning |
| --- | --- |
| `task_id`, `model`, `scope`, `schema_version`, `evidence_kind` | Task identity and explicit evidence classification. |
| `base_paths` | Nonempty source-directory bindings. Each binding has `path`, `version`, and optional expected `sha256`. |
| `transplant_path`, `landing_dir`, `write_paths` | Existing TARGET root, relative landing path, and relative authorized writes. |
| `base_env`, `target_env` | Python executable, exact `python_version`, environment `version`, and versioned `manifest` binding. |
| `assets` | In v1, required dataset, checkpoint, tokenizer, and config bindings, plus an optional probe. In v2, task-declared bindings. |
| `base_launch` | Source-contained Python entrypoint and cwd, argument array, environment whitelist, timeout, and extra artifact paths. |
| `target_launch` | `pending_candidate`, framework, entrypoint constraint, and `bind_before: formal_acceptance`. |
| `training` | Seed, precision, per-rank micro-batch, world size, gradient accumulation, optimizer and scheduler names and configs, step window, and sample order. V1 also requires capture points. |
| `metrics` | V2 only. Each metric name maps to `required` and `semantics`. |
| `comparison` | V1 uses deterministic FP32 bits with at least two BASE runs, or non-deterministic tolerance with at least three BASE runs and a versioned calibration binding. V2 requires explicit counts and an absolute difference rule. |
| `budget` | GPU allocation, maximum BASE runs, allocated GPU-hours, wall seconds, and repair rounds. GPU tasks also require a positive integer `min_free_memory_mib` per selected device. |

Relative input paths resolve against the input task file's directory. Landing and write paths resolve against TARGET.
`..`, absolute write paths, symlink escapes, immutable-input overlap, and freeze-output overlap are rejected.
Containment checks compare existing filesystem identities and ancestors, including existing ancestors of missing leaf paths.
The expanded contract records canonical relative `landing_dir` and `write_paths` without the input symlink aliases.
Revalidation rejects redirects of those scopes and replacement of their existing directories, using frozen device and inode identities.
Ordinary TARGET file edits and creation of previously missing scopes remain allowed within the frozen boundaries.
Source directories and directory assets use sorted tree SHA-256 digests. `.git` directories and their case variants are excluded.
Launch paths cannot use those excluded subtrees unless a separate source binding hashes the subtree itself.
Files use byte SHA-256 digests. Directory bindings must contain files and cannot contain symlinks or special files.
Version labels describe provenance. Digests bind actual bytes and are checked before and after each run.
An optional supplied digest must match. Canonical JSON uses sorted keys, compact separators, UTF-8, finite values, and a final newline.
The published `task.yaml` uses canonical JSON, which is valid YAML.

Environment identity includes the executable digest, exact Python version, observed prefixes, environment version, and manifest digest.
The manifest must describe the owner-controlled immutable environment or container, including package and native-library versions.
Preflight does not independently hash an entire Python installation or establish container immutability.
Preserving the lexical executable path keeps a virtual environment's `sys.prefix` intact.

`base_launch.args` supports only these placeholders: `{output_dir}`, `{seed}`, `{start_step}`, `{steps}`, and asset names such as `{config}`. V2 rejects asset names that collide with built-in placeholders. A v2 `probe`, if declared, uses the same binding format as any other asset.
The arguments must bind `{output_dir}`. There is no shell expansion or command override.
`env` permits `PATH`, `PYTHONPATH`, `CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `TOKENIZERS_PARALLELISM`, `NCCL_DEBUG`, and `CUBLAS_WORKSPACE_CONFIG`.
The runner does not inherit the caller's environment. `PYTHONPATH` entries must be absolute source-contained paths.
Caches, HOME, and temporary files point inside the attempt directory. User-site imports and bytecode writes are disabled.
For GPU tasks, Preflight checks the local NVIDIA inventory and the explicitly selected devices.

## Collection protocol

The runner calls `[base_env.python, '-B', base_launch.entrypoint, *expanded_args]` with the bound cwd and environment.
The official entrypoint or an owner-reviewed probe must perform the real training and emit the following files in `{output_dir}`.
Declaring a file does not establish its provenance. The task owner must review the native-entrypoint and probe binding for live acceptance.

`metrics.jsonl` has one record per global optimizer step and rank. No missing or duplicate pairs are allowed.
The step window is `[start_step, start_step + steps)`.

### Version 1 metrics

All metrics and gradient-channel scalars must be finite FP32 values.
The metric keys are exactly `step`, `rank`, `loss`, `grad_norm`, `lr`, and `gradients`.
For example, a task with the `post_sync_pre_clip` gradient channel emits:

```json
{"step":0,"rank":0,"loss":1.0,"grad_norm":0.5,"lr":0.001,"gradients":{"post_sync_pre_clip":0.25}}
```

The `gradient_capture` list names the required channels and capture positions. `lr_capture` names the LR sampling position.
The owner must define each scalar's meaning in the native config or probe. This runner checks completeness, not gradient equivalence against TARGET.

### Version 2 metrics and comparison

V2 replaces `training.gradient_capture` and `training.lr_capture` with top-level metric declarations. The following is a contract fragment:

```yaml
schema_version: "2"
metrics:
  objective: {required: true, semantics: "Mean objective after each optimizer step"}
  residual: {required: false, semantics: "Optional residual norm after the update"}
comparison:
  base_repetitions: 1
  target_repetitions: 3
  rule: {kind: absolute_difference, metric: objective, atol: 0.001, inclusive: true}
```

Each record contains exactly `step`, `rank`, and `metrics`. For example:

```json
{"step":0,"rank":0,"metrics":{"objective":0.25}}
```

Declare at least one required metric. Each record must contain every required metric. Optional metrics may be absent. Unknown metric names, duplicate JSON keys, booleans, nonnumeric values, and values outside the finite float range are rejected.

Both repetition counts are independent positive integers. The rule names a required metric and declares a finite, nonnegative tolerance. `inclusive: true` specifies `<= atol` for absolute difference. `false` specifies `< atol`. The Task freezes the rule for Judge to consume in BASE versus TARGET comparison. V2 Prepare validates each BASE run and does not compare BASE runs to each other.

### Shared artifacts

`samples.json` is a mapping from string rank IDs to ordered sample IDs.
Each rank must have `steps * micro_batch_size * gradient_accumulation_steps` entries.
The file must equal `training.sample_ids_by_rank`.
For a real GigaBrain task, derive this plan from the native DataLoader. Do not substitute sample IDs from a fixture.

`effective.json` contains exactly `training` and `assets`.
`training` equals the frozen training mapping. `assets` maps each asset name to its frozen SHA-256.
The runner exposes the frozen task path as `MODELADAPTER_CONTRACT` for audited collection code.
The collector must observe effective native settings, not copy requested settings without validation.
Any extra required raw files are declared in `base_launch.artifacts`.
Artifact paths must be relative and cannot replace runner-owned logs or invocation records.

The runner saves stdout, stderr, argv, cwd, selected environment, exit status, elapsed time, and allocation time for every attempt.
For GPU attempts, `task.runner.check_gpu_launch(gpu_inventory, min_free_memory_mib, attempt)` writes `gpu-guard.json` before launch, including when admission fails. It records UTC time, selectors, UUIDs, used/free/total memory in MiB, utilization, and compute processes. It blocks changed mappings, selected devices with compute processes or nonzero utilization, and devices below the frozen free-memory floor. Used memory alone does not block launch.
Task also calls this guard for TARGET with the bound device mapping and frozen memory floor. Preserve the snapshot with both sides' timing results. `performance_may_be_affected` marks observed memory use or compute activity on visible GPUs. The flag does not assign a cause or prove that the load continued during the run. A clear snapshot does not reserve a GPU or prove exclusive access.
A failed or timed-out process does not publish a freeze. Timeout kills and waits for the process group.
A process that leaves descendants running is also rejected and its process group is killed.
There are no automatic BASE retries. The declared repetitions are the exact successful-run plan.
For v1, deterministic repetitions must match FP32 bit representations. The expanded v1 contract sets `comparison.target_repetitions` to one for deterministic tasks and to the BASE repetition count for non-deterministic tasks. Prepare freezes non-deterministic rules for the later Judge.

## Freeze record

A sibling atomic directory lock serializes publishers. Existing output directories, including empty or incomplete ones, are never reused.
Preparation uses a private staging directory on the destination filesystem.
Before atomic rename, the publisher validates every required artifact, task and GOAL digests, tool digests, and live inputs, then fsyncs the files and directories.
`freeze.json` binds the contract, BASE/assets, environments/launches, preparation tools, optional probe, GOAL, and a complete artifact manifest.
`freeze.sha256` hashes `freeze.json`.
The manifest includes every other file, including raw BASE files, invocation records, and `baseline/summary.json`.
Failure retains an unpublished staging directory with `failure.json`; the CLI reports its path.
An interrupted lock blocks retries until the task owner inspects the owner/staging record.
This prevents a recovery command from silently rerunning BASE after an ambiguous interruption.

`staged-inputs.json` records the expanded stages, checks, and TARGET constraint.
Verify requires the same schema version in `task.yaml`, `freeze.json`, `staged-inputs.json`, and `baseline/summary.json`. It also requires an exact preparation tool digest match. Verify an older freeze with the exact tool revision that produced it. Do not rewrite historical freezes.
Judge writes receipts under `<judge_root>/runs/<run_id>/receipts/`. See the [Judge reference](../judge/README.md) and [Workflow reference](../goal/workflow/README.md).
There is no placeholder `workflow.json` that could be mistaken for an executable Workflow.
`GOAL.md` is generated from the expanded contract, not separately maintained rules.

The local runner is for trusted task-owner preparation, not adversarial candidate execution.
Write-boundary validation and before/after hashes detect declared overlap and input changes. They are not an OS sandbox.
The owner must provide production read-only mounts, protected freeze storage, and isolated execution through the later trusted launcher.
A colocated SHA-256 sidecar detects accidental or unreconciled edits. It does not authenticate an attacker who can rewrite the entire freeze.
Keep the freeze digest in trusted storage and protect the published directory before allowing candidate access.

## Formal GPU TARGET evidence

`target` requires an existing freeze with `schema_version: "2"`, `evidence_kind: official_base`, and `budget.gpus > 0`.
It verifies the freeze, the task binding, the candidate fingerprint, the collector digest, the bubblewrap digest, and the frozen `min_free_memory_mib`.
The output must be a new absolute directory outside the candidate, the freeze, and the Judge root.

The candidate binding is a JSON document with exactly these fields:

```json
{
  "schema_version": "1",
  "task_id": "fixture-train",
  "frozen": "/absolute/run/frozen",
  "freeze_digest": "<sha256 of freeze.json>",
  "candidate": {"path": "/absolute/candidate", "sha256": "<tree fingerprint>"},
  "candidate_id": "c-<Judge snapshot digest>",
  "collector": {"path": "/absolute/collector.py", "sha256": "<sha256>"},
  "sandbox": {"path": "/absolute/bwrap", "sha256": "<sha256>"},
  "gpu": {
    "visible_devices": ["0"],
    "selected_uuids": ["GPU-..."],
    "min_free_memory_mib": 4096
  },
  "expected": {
    "registry": "...", "schema": "...", "dataset": "...", "model": "...",
    "trainer": "...", "builder": "...", "sampler": "..."
  },
  "repetitions": {"functional": 1, "data": 1, "numerics": 1}
}
```

`visible_devices` is a nonempty list of unique nonnegative integer indices, and `selected_uuids` is a same-length list of unique physical GPUs.
Both list lengths must equal the frozen `budget.gpus` and `training.world_size`.
`repetitions.functional` and `repetitions.data` are exactly one. `repetitions.numerics` must equal the frozen `comparison.target_repetitions`.
Use the candidate ID from the Runtime record. Managed Workflow derives it from the Judge snapshot digest. The separate `candidate.sha256` field uses the Task tree fingerprint.

The Task uses the smaller of the frozen wall limit and GPU seconds divided by allocated GPUs. The [Workflow bridge](../goal/workflow/README.md#formal-target-workflow) also supplies `MODELADAPTER_TARGET_DEADLINE` as an absolute Unix timestamp to shorten the window to the remaining allowance. The supervisor enforces that cutoff independently of Workflow polling. Standalone callers must account for previous allocations themselves.

Before the collector runs, `task.runner.check_gpu_launch` writes `gpu-guard.json` and rejects busy, mismapped, or undersized GPUs.
The collector runs in `task.gpu_sandbox.GpuSandbox` with every selected `/dev/nvidia<N>` and auxiliary NVIDIA control nodes.
The snapshot, collector, contract, and assets are read-only; only the run output is writable. Networking, PID, IPC, and UTS namespaces are unshared. A fresh `/proc` is mounted for the unshared PID namespace.
When the frozen TARGET Python is inside a virtualenv outside `/usr`, its lexical venv root is bound read-only; `PATH` includes `/usr/local/bin` for the host `torchrun`.
The sandbox exposes `CUDA_VISIBLE_DEVICES` as the comma-separated selected allocation. It does not expose unselected GPU devices.
`LD_LIBRARY_PATH` preserves any host entries and appends the verified CUDA/torch/UCC/UCX/OpenMPI locations.
`MODELADAPTER_TEST_BWRAP` is a test-only override. Production bindings must name the actual protected bubblewrap executable and its digest.

For each check and declared numeric repetition, the collector writes `functional/run-001/functional.json`, `data/run-001/{data.json,samples.json}`, or `numerics/run-00N/{effective.json,samples.json,metrics.jsonl}`.
Each run also has `invocation.json`, `stdout.log`, and `stderr.log`.
The publisher records the invocation schema and hashes of every required artifact, then writes `target-record.json` and renames the staging directory atomically.
Published directories are mode `0500`; files are mode `0400`. Existing output is never overwritten.
An unpublished failure retains its staging directory and `failure.json` for inspection.
This command establishes the protected TARGET evidence path. The checked-in tests use fixtures and do not establish a real GPU result; formal acceptance requires a successful real run and the protected Judge Final Contract receipt.

## CPU fixtures

From the repository root, run the v2 round trips and rejection tests:

```sh
python3 -B -m unittest discover -s tests/task -t . -p 'test_task_contract_v2.py' -v
```

The tests create independent local inputs and run `scripts/run.sh preflight --task TASK --output NEW_RUN --allow-fixture`, then `scripts/run.sh prepare` with the same arguments, then `scripts/run.sh verify --frozen NEW_RUN`. The collectors run as real CPU subprocesses. The results establish fixture behavior only, not GPU behavior, TARGET equivalence, or formal acceptance.
