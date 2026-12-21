# Judge 契约

The Judge evaluates trusted local CPU fixtures and protected `official_target` evidence. A fixture `PASS`, including a Final Contract `PASS`, has `evidence_kind: local_fixture` and `formal_acceptance: false`. An `official_target` Final Contract `PASS` has `evidence_kind: official_target` and `formal_acceptance: true` only after the Task-published evidence and every required check verify.
The Judge never launches a collector in `official_target` mode. It reads the protected artifacts and rechecks their record. The optional bubblewrap path remains a CPU fixture launcher, not a production candidate sandbox.

## CLI for Runtime

Use a trusted command array prefix, for example `[absolute_python, "-m", "judge"]`, from a trusted import location. Append one of the following argument arrays. Do not interpolate them into a shell command.

```text
verify --task-id ID --candidate-id ID --check-id functional|data|numerics|integrity
accept --task-id ID --candidate-id ID
```

Set `MODELADAPTER_JUDGE_ROOT` to an absolute canonical path. Set `MODELADAPTER_RUN_ID` to the exact run ID. The Judge does not select a recent run or accept launch settings from command arguments. Exit codes are `PASS=0`, `FAIL=1`, `ERROR=2`, `INCONCLUSIVE=3`, and `NOT_RUN=4`. Stdout is one diagnostic JSON object for valid invocations. Neither stdout nor the exit code authorizes acceptance without the matching file receipt.

## Protected Runtime records

Runtime owns `<root>/runs/<run_id>/run.json`, `collector.py`, and `snapshots/<candidate_id>/`. Runtime reviews the collector, validates candidate admission and write scope, exports the immutable snapshot, and protects the Judge checkout, Python environments, dependencies, and Task freeze. Do not point `snapshots/` at an agent worktree. The root must be outside the freeze, the frozen inputs, and the editable TARGET. The root, its ancestors, run records, and receipts must not be writable by the candidate. Owner and mode checks on Judge paths are safeguards, not a sandbox. A same-user local fixture is trusted code and data. Do not run untrusted Python through this interface.

`run.json` is strict JSON with exactly these top-level fields:

| Field | Value |
| --- | --- |
| `schema_version` | `"1"`, the Runtime record version, independent of the freeze version. |
| `task_id`, `run_id` | Exact CLI task and environment run IDs. All IDs use `[A-Za-z0-9][A-Za-z0-9_.-]{0,79}`. |
| `mode` | `"local_fixture"` or `"official_target"`. A fixture freeze must declare `local_fixture` and zero GPUs. An `official_target` freeze must declare `official_base` and a positive GPU budget. |
| `frozen`, `freeze_digest` | Canonical absolute Task freeze directory and trusted SHA-256 of `freeze.json`. Do not learn this digest from candidate storage. |
| `judge_digest`, `workflow_digest` | SHA-256 values for the active Judge and Runtime workflow. Use `judge.bindings.judge_digest()` for the Judge source digest. The workflow digest is an opaque Runtime assertion. |
| `baseline_snapshot_digest` | Managed formal runs bind the initial TARGET snapshot before the first Goal. This stable field participates in the receipt's `run_binding_digest` across repairs. Legacy runs can omit it, which blocks delivery readiness. |
| `collector` | Exactly `sha256` of `collector.py` and positive integer `timeout_seconds` no greater than the frozen wall budget. |
| `expected` | Nonempty strings for `registry`, `schema`, `dataset`, `model`, `trainer`, `builder`, and `sampler`. Runtime supplies the approved identities. |
| `current_candidate` | Exactly `candidate_id` and `snapshot_digest`. Compute the latter with `judge.bindings.snapshot_digest(snapshot_path)`. The manifest hashes relative paths, directory modes, and file modes, sizes, and bytes. It rejects Git metadata, symlinks, hard-linked files, and special files. |
| `attempts` | Active entries keyed by frozen check ID, including `final_contract`. Each entry has `attempt_id` and integer Unix `valid_until` in seconds. Omit an entry if it has not been assigned. |
| `target` | Required when Judge loads an `official_target` run. A managed Workflow starts unbound and must populate this field before requesting any verdict. Exactly `path`, `record_sha256`, `candidate_id`, and `candidate_fingerprint` binding the protected target evidence. |
| `cpu_sandbox` (optional) | Canonical `path` and `sha256` of operator-owned bubblewrap. The effective launch and run bindings include this record. A missing, changed, or unusable binary does not fall back to unsandboxed execution. |

Runtime must take the exclusive `flock` on `<run>/.runtime.lock` to atomically replace `run.json`. Do not unlink lock files. Runtime must not edit active snapshots, collectors, or raw evidence. Give an edited candidate a new snapshot and ID. Use a new attempt ID for explicit retries, and a new `final_contract` attempt when replacing the check set behind an already published final receipt. Do not reuse an attempt ID with a different expiration. Judge serializes attempts separately and rechecks the current candidate and attempt under the Runtime lock before publishing.

## Collector and comparison

For an unsandboxed `local_fixture`, Judge invokes `[frozen_target_python, "-I", "-B", "<run>/collector.py", ...]` with `--check-id`, `--snapshot`, `--output-dir`, `--contract`, `--attempt-id`, and one-based `--repetition`. It uses a fixed environment and its own output directory as cwd. The collector must exercise the real fixture path, derive observations from the objects and sampler it actually used, and publish evidence in that directory. Do not copy requested values or candidate-authored status as observations. Judge ignores collector stdout and stderr. It records the actual invocation and observes timeout, exit, and lingering process groups. These checks are not process isolation.

With `cpu_sandbox`, bubblewrap launches the collector in a separate user, PID, mount, and network namespace. It mounts the snapshot, collector, frozen contract, and declared assets read-only. Only the attempt output and scratch space are writable. It does not mount the Judge root, receipts, host process tree, or GPU devices. The path requires Linux and system Python under `/usr/bin`. It neither establishes trusted observation for untrusted model code nor authorizes a formal run. Set `MODELADAPTER_TEST_BWRAP` to a canonical binary path to run `tests.judge.test_cpu_isolation`.

Before each isolated fixture launch, Judge synchronously checks the pinned bubblewrap file and its protected path. It then runs a trusted system command with the collector’s namespace flags and exact launch mounts, including the snapshot, contract, output and assets. The probe subprocess gets up to five seconds within the remaining fixture wall-time budget. Collector launch uses the time left after verification and the probe. A file or command validation error, failed probe, or expired wall-time budget returns `ERROR` before starting the collector. File validation errors retain their diagnostic, and a probe failure reports `CPU sandbox unavailable`. Judge discards both probe and collector stdout and stderr.

## Protected TARGET evidence

An explicit [operator launcher](../task/README.md#operator-launcher) is bound by protocol, path and digest. Judge cross-checks the recorded launcher and successful exit in each invocation. Deployment review is responsible for testing OS isolation. Legacy Bubblewrap records keep their original structure.

`python -m task target` owns the GPU launch. The Judge must not invoke it. For `official_target`, `run.json.target` names the protected evidence directory and pins `target-record.json`. The Judge verifies:

- the canonical evidence path is outside the Judge root, freeze, and candidate snapshot;
- the record's task, freeze digest, contract digest, candidate ID, and candidate fingerprint;
- the candidate snapshot fingerprint still equals the recorded fingerprint;
- the pinned collector and isolation launcher paths and digests, the visible GPU selector list and one UUID per selector, and the frozen memory floor;
- `gpu-guard.json` has `status: idle`, matching selectors, an empty selected compute-app list, zero utilization, and sufficient free memory;
- every required raw artifact and `invocation.json` hash and every protected file mode.

The functional and data checks read `functional.json`, `data.json`, and `samples.json` from the protected run directories.
The numerics check reads every declared `effective.json`, `samples.json`, and `metrics.jsonl` repetition and compares them with the frozen BASE evidence.
The integrity check re-runs these record and snapshot verifications. A changed record, artifact, invocation, candidate, collector, sandbox, or GPU guard cannot produce `PASS`.
Missing or unexpected artifacts are blocked. Evidence directories must be mode `0500` and files mode `0400` (owner-rooted and not group/world writable).

| Check | Evidence and decision |
| --- | --- |
| `functional` | `functional.json` reports the resolved Registry entry, typed schema, and built Dataset, Model, and Trainer. Judge compares each observed identity to `expected`. |
| `data` | `data.json` reports the actual Builder and Sampler, including the identity of any fallback. `samples.json` must match the frozen ordered sample IDs for every rank. |
| `numerics` | Every TARGET repetition emits Task `metrics.jsonl`, `samples.json`, and `effective.json`. Judge validates coverage, duplicate keys and rows, finite scalars, and the effective settings and sample plan before comparison. |
| `integrity` | Judge runs Task freeze verification, pins its trusted digest, checks the current snapshot manifest, and validates the protected TARGET record when that mode is active. No collector runs. |

Numerics uses the frozen metric, tolerance, inclusive flag, and independent positive BASE and TARGET repetition counts. The Task does not specify how to reduce repetitions. The Judge policy for both evidence modes requires every BASE–TARGET pair to pass at each step and rank. Judge computes the worst cross-side gap from the extrema, without pairing runs by index or averaging. It compares exact decimal values from JSON observations against the frozen tolerance. It publishes the maximum gap as an exact rational string. An unsupported freeze fails binding before any collector runs. Verify archived freezes with their original checkout.

Judge accepts up to 32 TARGET repetitions in either mode. Each raw file it consumes or hashes is limited to 1 MiB. The compared metric token also has a limit of 1,024 significant digits and exponent magnitude. Unsupported or malformed observations cannot yield `PASS`. This version does not define tensor-layout or tensor-checksum extensions, a production dependency manifest, scheduler job recovery, or a run-wide budget manager.

## Receipts and recovery

Judge atomically publishes `<run>/receipts/<candidate_id>/<check_id>/<attempt_id>/receipt.json` with `body` and `body_sha256`. The hash covers the Task canonical JSON form of `body`. The receipt binds the task, scope, run and effective launch, current candidate digest, freeze, Judge, check, active attempt, and SHA-256 and size of each bounded artifact it used under `raw/`. BASE evidence is bound by the Task freeze digest. Both modes carry empty `job_ids`. Workflow records job associations separately. The digest detects corruption. The protected store, not the digest alone, establishes authority.

Replay validates the same protected binding, expiry, and raw hashes and returns the existing receipt without relaunching. If a check was interrupted after creating `raw/` but before publishing a receipt, the Judge blocks replay for that attempt. Runtime must first confirm that the old fixture process has stopped, then assign a new attempt. Keep the old evidence. An expired, corrupt, or conflicting active receipt blocks acceptance. A missing active receipt is `NOT_RUN`. If several checks do not pass, Final Contract precedence is `ERROR`, `FAIL`, `INCONCLUSIVE`, then `NOT_RUN`.

`official_target` receipts carry no `raw/` artifact hashes because the protected target record already pins them. Their `evidence_kind` is `official_target`. Only the Final Contract receipt in this mode sets `formal_acceptance: true`.

`accept` never launches a collector or trains. It revalidates the protected Runtime binding, Task freeze, active check receipts, and target evidence, then publishes or replays a final receipt with references and hashes for all required checks. Only all-current `PASS` receipts authorize publication. Runtime must recheck current bindings when consuming success. A previously valid receipt remains historical if its candidate or attempts cease to be current. Runtime can append Clawo evidence associations separately without editing Judge receipts.

## Reproduce

From the repository root:

```sh
python3 -B -m unittest discover -s tests/judge -t . -p 'test_judge*.py' -v
python3 -B -m unittest -v tests.judge.test_target
```

The fixture tests prepare a CPU freeze, create the protected records, and call the public CLI. The TARGET tests use a deterministic fake bubblewrap, `nvidia-smi`, and collector. They exercise the protected TARGET record, artifact hashes, multi-GPU command construction, no-network launch, final formal flag, and tamper rejection without a GPU. The results establish local CPU and fixture behavior only; they do not establish a real GPU run, TARGET equivalence, or production acceptance.
