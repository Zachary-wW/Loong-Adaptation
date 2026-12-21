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
`official_target` evidence is produced only by `target` from an `official_base` freeze with a positive GPU budget.
The Task result itself has `formal_acceptance: false`; only the Judge can publish a formal receipt after reading the protected evidence.

## Discover idle GPUs

Select an authorized execution environment with your existing tools. Run the following commands from the repository root **inside that environment**. A remote client should execute the entire command there, including output redirection. Use paths and variables from that environment.

```sh
python3 -m task.resources --gpus "$world_size"
python3 -m task.resources --gpus "$world_size" \
  --peak-mib "$measured_peak_mib" --margin-mib "$margin_mib" > "$run/allocation.json"
```

Discovery samples `nvidia-smi` and honors `CUDA_VISIBLE_DEVICES` with numeric indices or full GPU UUIDs. Each selected device must retain its index, UUID and capacity, have no compute processes, show zero utilization and meet the free memory floor in every sample. Devices are ranked by minimum observed free memory, then by index. To compare several workers, probe each separately using the operator's tools. Keep each result with its worker and bind on that same worker. Recheck after a worker change.

Use a measured per-device peak for a comparable workload plus headroom, or an explicit `--min-free-memory-mib`. Without a floor, `idle_only` reports idle devices with unknown capacity for the workload. Only `available` carries a usable floor. Keep the full discovery record when passing it to a binder. `validate_allocation` checks the ordered device and UUID lists, at least two observations, the per-device free-memory minima and the declared floor. If supplied, the measured peak plus margin must equal that floor. These checks cannot prove the worker is still idle. `unavailable` exits 2. A nonzero `probe_errors` count indicates a failed observation. Discovery never schedules a job or reserves devices.

## Placement checks

`goal inspect` takes the owner’s explicit `write_paths`. Formulation checks them
against the original input and rejects additions, omissions or duplicates.
For tasks with `placement`, specify `model_key` and a `paths` mapping with
exactly those paths. The landing directory must have the `model` role. Use
non-overlapping canonical paths. `reference_packages` contains optional sibling
names for inspection. These names confer no write access. When the framework
uses a distinct family identifier, set `placement.registration_value` in the
reviewed input. The declaration named by the uppercase model key must then
use exactly that string literal. Omit it to require the model key itself.

| Role | Static check |
| --- | --- |
| `model`, `data` | The landing package needs a Python module outside `__init__.py` defining a top-level class or function. Imports, constants and empty files alone do not count. Check common model, policy, dataset and sampler class names, base classes and conventional filenames. |
| `config`, `example` | Config accepts JSON, YAML, TOML and Markdown. Example scripts are checked for misplaced Python classes. |
| `registration` | Preserve the existing Python AST except supported key declarations, dictionary entries and lazy import builders for this model. |
| `shared` | Preserve the class inventory and reject changes to conditional branches naming this model key. |
| `log` | Only an individual Markdown file. |

Preflight hashes the protected portion of TARGET before editing. The managed
Workflow checks a staged snapshot before publishing it and rechecks any reused
snapshot. Direct TARGET binding also checks the snapshot before allocating a
training attempt. The following read-only commands run the same placement rules.

```sh
# Before freeze, task.yaml must point to an unchanged TARGET and draft must be separate.
python3 -m scripts.check_placement --task "$task" --candidate "$draft"
# After freeze, use the task's editable workspace and recorded baseline.
python3 -m scripts.check_placement --frozen "$frozen"
```

These checks never import the candidate. They cover common structural errors.
Review dynamic imports, code reuse, framework semantics and the actual runtime
builders separately. Tasks without a plan retain the Workflow path checks.
The diagnostic command requires a plan and issues no receipt.

## Contract fields

New tasks require `schema_version: "2"`. Goal and recipe commands supply it automatically. Other record types have independent schemas. Unknown fields and duplicate YAML keys are rejected.
`training` normalizes to `train`. The frozen stages are `adaptation` and `precision`.
The unique required checks are `functional`, `data`, `numerics`, `integrity`, and `final_contract`.
The current CLI supports `train` and `training`. Other scopes are not exposed by this CLI.

| Field | Meaning |
| --- | --- |
| `task_id`, `model`, `scope`, `schema_version`, `evidence_kind` | Task identity and explicit evidence classification. |
| `base_paths` | Nonempty source-directory bindings. Each binding has `path`, `version`, and optional expected `sha256`. |
| `transplant_path`, `landing_dir`, `write_paths` | Existing TARGET root, relative landing path, and relative authorized writes. |
| `placement` | Optional owner-approved mapping of component roles to the exact write scope. See [placement checks](#placement-checks). |
| `base_env`, `target_env` | Python executable, exact `python_version`, environment `version`, and versioned `manifest` binding. |
| `assets` | Task-declared bindings for inputs such as checkpoints, datasets and probes. |
| `base_launch` | Source-contained Python entrypoint and cwd, argument array, environment whitelist, timeout, and extra artifact paths. |
| `target_launch` | `pending_candidate`, framework, entrypoint constraint, and `bind_before: formal_acceptance`. |
| `training` | Seed, precision, per-rank micro-batch, world size, gradient accumulation, optimizer and scheduler names and configs, step window, and sample order. |
| `metrics` | Each metric name maps to `required` and `semantics`. |
| `comparison` | Explicit BASE and TARGET counts and an absolute difference rule for a required metric. |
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

`base_launch.args` supports only these placeholders: `{output_dir}`, `{seed}`, `{start_step}`, `{steps}`, and asset names such as `{config}`. Task rejects asset names that collide with built-in placeholders. A `probe`, if declared, uses the same binding format as any other asset.
The arguments must bind `{output_dir}`. There is no shell expansion or command override.
`env` permits `PATH`, `PYTHONPATH`, `CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `TOKENIZERS_PARALLELISM`, `NCCL_DEBUG`, and `CUBLAS_WORKSPACE_CONFIG`.
The runner does not inherit the caller's environment. `PYTHONPATH` entries must be absolute source-contained paths.
Caches, HOME, and temporary files point inside the attempt directory. User-site imports and bytecode writes are disabled.
For GPU tasks, Preflight checks the local NVIDIA inventory and the explicitly selected devices. If supplied, `base_launch.gpu_uuids` must match those devices in rank order. Both BASE and TARGET recheck occupancy and memory before launch.

## Collection protocol

The runner calls `[base_env.python, '-B', base_launch.entrypoint, *expanded_args]` with the bound cwd and environment.
The official entrypoint or an owner-reviewed probe must perform the real training and emit the following files in `{output_dir}`.
Declaring a file does not establish its provenance. The task owner must review the native-entrypoint and probe binding for live acceptance.

`metrics.jsonl` has one record per global optimizer step and rank. No missing or duplicate pairs are allowed.
The step window is `[start_step, start_step + steps)`.

### Metrics and comparison

Declare metrics and the comparison rule at the top level of the task.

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

Both repetition counts are independent positive integers. The rule names a required metric and declares a finite, nonnegative tolerance. `inclusive: true` specifies `<= atol` for absolute difference. `false` specifies `< atol`. The Task freezes the rule for Judge to consume in BASE versus TARGET comparison. Prepare validates each BASE run and does not compare BASE runs to each other.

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
Verify requires the same schema version in `task.yaml`, `freeze.json`, `staged-inputs.json`, and `baseline/summary.json`. It also requires an exact preparation tool digest match. Verify older freezes with the exact tool revision that produced them. Regenerate tasks from reviewed inputs for new runs. Changing only the version field cannot supply the missing metrics or comparison semantics. Do not rewrite historical freezes.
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
It verifies the freeze, the task binding, the candidate fingerprint, the collector and isolation launcher digests, and the frozen `min_free_memory_mib`.
The output must be a new absolute directory outside the candidate, the freeze, and the Judge root.

This example uses a legacy Bubblewrap binding. The [operator launcher](#operator-launcher) adds one field inside `sandbox`.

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
The operator supplies a protected isolation executable outside the candidate snapshot. Task verifies the executable and its digest at binding, before each invocation and again before publication. The GPU path ignores `MODELADAPTER_TEST_BWRAP`. Unknown protocols, launcher failures and missing evidence block publication. There is no automatic fallback.

For each check and declared numeric repetition, the collector writes `functional/run-001/functional.json`, `data/run-001/{data.json,samples.json}`, or `numerics/run-00N/{effective.json,samples.json,metrics.jsonl}`.
Each run also has `invocation.json`, `stdout.log`, and `stderr.log`.
The publisher records the invocation schema and hashes of every required artifact, then writes `target-record.json` and renames the staging directory atomically.
Published directories are mode `0500`; files are mode `0400`. Existing output is never overwritten.
An unpublished failure retains its staging directory and `failure.json` for inspection.
This command establishes the protected TARGET evidence path. The checked-in tests use fixtures and do not establish a real GPU result; formal acceptance requires a successful real run and the protected Judge Final Contract receipt.

### Operator launcher

Use this option only when the deployment already provides an independently reviewed isolation launcher. The operator controls this binding, the executable, its dependencies and its policy. The candidate must have no write access to them. The launcher runs on the selected worker regardless of how the user connected to it.

```json
{
  "protocol": "launcher-v1",
  "path": "/absolute/path/to/operator-launcher",
  "sha256": "<sha256 of operator-launcher>"
}
```

Task starts the pinned executable directly with the argument array below. The `--gpu` pair repeats in rank order and `--asset` repeats for each distinct absolute asset path.

```text
<launcher> --protocol launcher-v1
  --python <frozen-target-python> --collector <pinned-collector>
  --snapshot <candidate> --contract <frozen-task.yaml> --output-dir <attempt>
  --gpu <index> <UUID> --asset <path>
  --check-id <check> --attempt-id <id> --repetition <ordinal>
```

The working directory is the attempt output. Task supplies only `PATH`, `LANG`, `PYTHONDONTWRITEBYTECODE` and the bound `CUDA_VISIBLE_DEVICES`. The launcher sets up runtime libraries, the isolated identity and filesystem view. It runs the given Python with `-I -B`, the collector and its snapshot, output, contract and check arguments, translating paths into that view as needed. It must wait for all processes, propagate failure and stop on cancellation or parent death. The operator must handle abrupt loss of the worker, including forced termination that prevents Task cleanup. Task enforces the original deadline and checks for leftover processes in the launch group.

Before enabling this protocol, verify that the candidate cannot read BASE results, Judge storage or credentials, write to inputs, access the network or open unallocated GPUs. Expose only the requested task file from the freeze. Keep writes within the attempt and private scratch. Reject a launch if any required protection is unavailable. Device visibility variables alone do not restrict device access. The executable digest identifies the launcher but cannot prove the OS enforced these restrictions.

### Existing Bubblewrap bindings

Omitting `protocol` preserves the original Bubblewrap arguments and record format. This path uses the selected NVIDIA device nodes, read-only inputs, private network, PID, IPC and UTS namespaces, and fresh `/proc` and `/dev/shm`. It mounts the Python environment read-only and extends the host library search path with CUDA and communication libraries. A failed preflight remains a failure.


## CPU fixtures

From the repository root, run the metric round trips and rejection tests:

```sh
python3 -B -m unittest discover -s tests/task -t . -p 'test_metric_contract.py' -v
```

The tests create independent local inputs and run `scripts/run.sh preflight --task TASK --output NEW_RUN --allow-fixture`, then `scripts/run.sh prepare` with the same arguments, then `scripts/run.sh verify --frozen NEW_RUN`. The collectors run as real CPU subprocesses. The results establish fixture behavior only, not GPU behavior, TARGET equivalence, or formal acceptance.
