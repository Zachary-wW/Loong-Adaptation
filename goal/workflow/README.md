# Clawo Workflow 参考

Run commands from the repository root. Existing runs bind their original entry path and source digest. Finish those runs in their original checkout. For new runs use `python3 -m goal.workflow` and point the launch wrapper at `goal.workflow.provisioning.target_bridge`.

The staged Workflow uses a [per-run Clawo process](../../docs/design/clawo-embedded.md). It starts automatically and does not require a TCP port, HTTP service or bearer token. For new runs replace `clawo_url` and `token_file` with `clawo_package` or set `WORKFLOW_CLAWO_PACKAGE`. Historical runs retain their original checkout and runtime requirements.

## Optional repair hints

Managed runs may include `"rsi_policy": {"version": "1", "rules": {}}` in the Workflow configuration to record diagnostic events. To enable hints, supply a reviewed policy from an [offline RSI experiment](../../scripts/rsi/README.md). The policy digest is part of the Goal objective. The existing routing predicate and budget must authorize the repair before a hint can appear. Omit the field to disable both recording and hints.

### Placement before training

For a managed task with a frozen `placement` plan, each Goal runs through a
placement verifier before the usual Judge checks. A mismatch inside the allowed
tree can reopen adaptation, even after a precision edit. Both routes spend
the same repair budget. Changes outside the write scope, invalid snapshots,
and missing evidence block the run. The direct TARGET command only validates
the snapshot and cannot open a Goal.

A rejected draft stays in the editable workspace. During repair the
`placement` object in `handoff.json` contains `signal`, `path`, `line`
(nullable) and `draft_digest`. The `checks` map is empty. `candidate_id` and `snapshot_digest`
identify the previous snapshot. This handoff omits the Judge's environment-bound
`candidate_digest` because a TARGET binding may not yet exist. The workflow correlates `attempts.json` with Clawo evidence
before sending a repair or allowing Judge checks. The rejected draft gets no
TARGET job or Judge receipt. With a policy, the RSI event contains a diagnostic
ID and signal without source paths. Keep the Clawo bundles for offline review.

## Start and recover a run

Prepare an `official_base` freeze and the [TARGET bridge configuration](#formal-target-workflow). Run the trusted CLI outside the candidate workspace.

```sh
python3 -m goal.workflow start --root "$judge_root" --run-id "$run_id" --frozen "$freeze" --config "$config"
python3 -m goal.workflow status --root "$judge_root" --run-id "$run_id"
python3 -m goal.workflow resume --root "$judge_root" --run-id "$run_id"
```

Use the same Python, source and run directory while a run is active. Keep the repository, freeze and Judge root outside the editable candidate. The configuration can bind the absolute `clawo_package` and `node` paths. The default engine is `codex`. The runtime verifies the pinned Clawo 8.6.0 package and requires Node 22.

`start` saves the binding before launch. If the response is lost, check the original run ID. `resume` can recover a known detached run within budget. `cancel` requests cancellation through Clawo. Check the terminal status. For a TARGET job already submitted, use the operator’s scheduler or bridge to check its state, stop it when required, and confirm resource release. `runner.log` records diagnostics and private `runner.sock` serves local requests during the run. Status reports `accepted` only for the current candidate and its complete evidence.

## Formal TARGET Workflow

Use this path only in a Linux deployment where an operator has already provisioned four distinct non-root candidate, launch, collector, and Judge identities, private role directories, a GPU-capable Task sandbox, and a fixed launch-role entry point. Keep source and mounted assets immutable. Use a fresh Judge run directory and a separate protected TARGET evidence root.

The Workflow config binds `clawo_package`, `collector`, `expected`, and `target_bridge`. The bridge `argv` prefix is fixed, and `files` names every trusted dependency not already covered by the Workflow fingerprint.

```json
{
  "clawo_package": "/srv/loong-adaptation/runtime/node_modules/@enderfga/claw-orchestrator",
  "collector": {
    "path": "/srv/loong-adaptation/source/collector.py",
    "timeout_seconds": 60
  },
  "expected": {
    "registry": "Recipe",
    "schema": "Recipe",
    "dataset": "Dataset",
    "model": "Model",
    "trainer": "Trainer",
    "builder": "Builder",
    "sampler": "StrideSampler"
  },
  "target_bridge": {
    "protocol": "2",
    "transport": "stdio",
    "argv": [
      "/srv/loong-adaptation/bin/target-bridge",
      "--state", "/srv/loong-adaptation/target-state",
      "--template", "/srv/loong-adaptation/target-template.json"
    ],
    "files": [
      "/srv/loong-adaptation/source/goal/workflow/provisioning/target_bridge.py",
      "/srv/loong-adaptation/target-template.json"
    ],
    "provisioning": "/srv/loong-adaptation/execution.json",
    "evidence_root": "/srv/loong-adaptation/judge-evidence",
    "timeout_seconds": 60
  }
}
```

`/srv/loong-adaptation/bin/target-bridge` must be the deployment's fixed launch-role entry point. It must start `goal.workflow.provisioning.target_bridge` with the repository's trusted Python while the process already has the provisioned launch identity. The adapter itself does not change users. `execution.json` is the strict role manifest consumed by `goal.workflow.provisioning.execution.load_manifest`; Workflow freezes the manifest, absolute candidate launcher path, and launcher digest. The adapter also calls `check_readiness(..., process_role: "launch")` before every query or submit.

The TARGET template below uses Bubblewrap. To use an existing deployment launcher, replace only the `sandbox` object with the [operator launcher binding](../../task/README.md#operator-launcher). The bridge carries that binding into Task. The separate Clawo candidate launcher, role checks, GPU guard and job budget still apply.

```json
{
  "schema_version": "1",
  "isolation": "externally-provisioned-linux-v1",
  "repository": "/srv/loong-adaptation/source",
  "python": "/srv/loong-adaptation/venv/bin/python",
  "env": {
    "PATH": "/usr/bin:/bin",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "MODELADAPTER_PYTHON": "/srv/loong-adaptation/venv/bin/python"
  },
  "sandbox": {
    "path": "/usr/bin/bwrap",
    "sha256": "<sha256 of bwrap>"
  },
  "gpu": {
    "visible_devices": ["0", "1"],
    "selected_uuids": ["GPU-example-0", "GPU-example-1"],
    "min_free_memory_mib": 4096
  },
  "evidence_root": "/srv/loong-adaptation/launch-evidence",
  "allowed_roots": {
    "candidate": ["/srv/loong-adaptation/target-state"],
    "collector": ["/srv/loong-adaptation/source"],
    "frozen": ["/srv/loong-adaptation/frozen"]
  },
  "provisioning": "/srv/loong-adaptation/execution.json"
}
```

### Cross-user evidence transfer

Use `transport: stdio` for separate Judge and launch UIDs. The operator must restrict the bridge wrapper to trusted callers, preserve binary standard streams, and keep diagnostics on stderr. The default `path` transport supports existing external adapters that already manage file transfer.

- Workflow runs with Judge access. Keep its private run root and `judge-evidence` separate. Use dedicated launch-owned `0700` directories for `target-state` and `launch-evidence`. Both identities need read access to the same frozen inputs, collector source, sandbox executable and trusted dependencies. Protect the source files against replacement. Keep Judge's copy of the provisioning manifest Judge-owned. The launch side may use an identical read-only copy. Include `launcher_sha256` in the manifest when only launch can read the candidate launcher. The launch adapter verifies that digest and the manifest digest.
- The wrapper receives `query`, `submit` or `fetch` with `--request -`. Workflow sends one JSON line on stdin. Only submit appends the snapshot. The launch adapter rebuilds the tree under its private state root and checks its Judge digest before starting Task. Size the transfer timeout and temporary storage for the full tree.
- After successful cleanup, fetch returns the keyed record, GPU guard, declared artifacts and invocations. Workflow stages these bytes under Judge ownership and replays the record before atomic publication and binding. Keep logs and additional training outputs in the launch store. A truncated transfer cannot publish evidence.
- The operator supplies the identity transitions for Clawo and the sandbox, including read-only access to the current Goal handoff and the agreed collector identity. The adapter neither provisions accounts nor grants access to Judge's private directory.

### Budget and recovery

Before spawning a detached supervisor, the adapter persists the request, binding and job state. The supervisor enforces the earliest of the Workflow deadline, remaining wall time and remaining GPU seconds divided by GPU count. It passes the same cutoff to Task, waits for exit and records completion time independently of queries. Task remains the sole collector entry point. Missing process identity, lost supervision and unconfirmed cleanup block acceptance. Inspect the original job and verify resource release through the operator before retrying. Retain failed staging and logs.

Start the run with:

```sh
python3 -B -m goal.workflow start --root /srv/loong-adaptation/judge \
  --run-id gpu-01 --frozen /srv/loong-adaptation/frozen/task-01 \
  --config /srv/loong-adaptation/workflow.json
```

`start` records the initial protected snapshot digest in `run.json.baseline_snapshot_digest` before submitting the Workflow. Retain `snapshots/c-<baseline_snapshot_digest>/` for [delivery](../../scripts/delivery/README.md). GPU allocation can begin when Clawo dispatches a verifier. The compiled spec puts the frozen absolute provisioning launcher on both the adaptation and precision Goal nodes, so a formal run cannot silently fall back to same-user Goal execution. After the Goal's candidate passes capture and any placement checks, the first Judge verifier asks the bridge to query by the immutable run/candidate/TARGET key, and submits only after an authoritative `absent`. Later verifiers reuse the bound protected record. A Numerics-only failure routes to the Precision Skill; its new candidate gets a new key and immutable evidence directory. `status` and `resume` reconcile Clawo and local records without submitting a TARGET job. If no target has been bound yet, they return an unbound handoff with `accepted: false` and `formal_acceptance: false`.

The ledger subtracts frozen BASE GPU hours and all submitted or known TARGET usage, including failed attempts. Account separately for diagnostics and other runs. The request budget carries the frozen GPU and wall maxima plus the remaining cumulative allowance from all submitted or known TARGET jobs. Workflow rejects lower counters, status regressions, cleanup revocation, a known job that turns absent, a job that fails or remains unclean, and an over-budget reply. A restart first queries the original key. A known job is never resubmitted.

Choose protocol `"2"` only for a bridge that preserves fractional seconds, serializes queries and submission under the same lock, keeps durable job identities, and guarantees idempotent submission. An authoritative `absent` on that bridge permits replay of the unchanged sealed request after a crash before acknowledgement, provided no job ID or evidence exists and budget remains. A missing state file inside an existing job directory blocks recovery. Omit `protocol` for legacy v1 bridges. The bundled adapter then rounds wall seconds up before multiplying by device count, and interrupted submissions with unknown outcomes require operator reconciliation. Upgrade the bridge before opting new workflows into v2.

A successful status reply alone cannot authorize a verdict. On success it reads `target-record.json`, verifies the candidate relation, and calls `judge.target.load` against the frozen task, candidate snapshot, collector, sandbox, GPU guard, artifacts, and invocations before binding `run.json["target"]`. Only then does the Judge CLI evaluate checks in `official_target` mode. The terminal handoff copies `formal_acceptance` from the current Final Judge receipt. A successful terminal result requires Clawo `completed`/`verified`, a passing Final Contract, that Final receipt, and all replayed checks.

## Judge receipts and scheduler jobs

Workflow always invokes `python -s -B -m judge` from the trusted repository with a minimal environment and explicit `MODELADAPTER_JUDGE_ROOT` and `MODELADAPTER_RUN_ID`. `judge_argv` and `judge_files` are rejected. Judge owns `receipts/<candidate_id>/<check_id>/<attempt_id>/receipt.json`. Workflow uses the Judge binding and replay validators and never uses Judge stdout as a verdict. If a receipt already exists and passes replay, Workflow does not start a Judge subprocess.

An authenticated `FAIL` from Functional or Data can route to Adaptation. A Numerics-only `FAIL` can route to Precision. Each repair spends one unit of `max_repair_rounds`. The CPU Judge does not mark errors as transient, so Workflow does not retry failed checks automatically. `ERROR`, `INCONCLUSIVE`, `NOT_RUN`, expired and missing receipts block. The run-level verifier calls `accept` only after the Precision Gate passes for the active candidate and attempts. For a terminal run, Workflow replays all required Judge receipts and the Final receipt under `.runtime.lock`. `accepted: true` also requires Clawo `completed`, `verified`, and a passing `runContractVerdict` with matching evidence. The attempt and receipt expiry rules still apply to terminal status.

For the per-check scheduler fixture, the scheduler receives `query --key KEY` or `submit --key KEY`. Workflow persists the key before submission. The key binds the run, candidate, check, active attempt, and TARGET side. A successful reply echoes `key` and returns `result: "found"` with `job_id`, `status`, and `cleaned`. Only a definitive `result: "absent"` permits submission. The adapter must provide authoritative lookup and idempotent submission by key. A scheduled check needs a successful, cleaned fixture job. Workflow links its key and ID to the receipt reference and Clawo evidence in `attempts.json`. Judge receipts keep `job_ids: []`. The scheduler fixture does not launch the Judge collector.

Workflow takes `workflow.lock` before `.runtime.lock` and releases `.runtime.lock` before starting a scheduler or Judge subprocess. The ledger records scheduler state, receipt references, and evidence links. Only `run.json` records current candidate and active attempts. Only Judge publishes receipt bodies.

## Prerequisites for an isolated Docker run

A formal deployment requires these operator-provided resources:

- Distinct preauthorized non-root identities and private directories for the candidate, launch service, collector, and Judge. Use the deployment's UID and GID values. Keep directory ancestors and launcher dependencies under operator control.
- An operator-managed candidate launcher for the actual Clawo Goal, with an isolated workspace and the delivered Skill. It must enforce the candidate identity and confinement, drop trusted credentials and inherited file descriptors, and deny access to trusted control endpoints and evidence stores.
- A protected handoff from launch to collector and Judge. Bind observations to the frozen task, candidate, attempt, and Gate. Keep job lookup and submission idempotent across restart, and keep receipt publication exclusive to Judge.

`goal.workflow.provisioning.execution.check_readiness` checks Linux thread identity and filesystem metadata against operator-supplied provisioning. `clawo_candidate_launcher` builds a fixed Clawo launcher field but does not run or qualify the launcher. Workflow uses `load_manifest` to freeze the declared roles, and the runnable TARGET adapter requires launch-role readiness before reading or creating a job. These metadata checks do not establish child confinement, descriptor or credential handling, mount integrity, GPU exclusivity, or scheduler attribution. The readiness tests mock Linux metadata; they do not establish a formal Goal or TARGET run.

## Reproduce the CPU checks

Use Node.js 22 and a fresh npm prefix outside the checkout. Verify the cached tarball against the committed integrity before installing it. Use a writable cache copy if your shared npm cache is read-only.

```sh
probe=$(mktemp -d)
npm pack --offline --ignore-scripts --pack-destination "$probe" \
  https://registry.npmjs.org/@enderfga/claw-orchestrator/-/claw-orchestrator-8.6.0.tgz
archive="$probe/enderfga-claw-orchestrator-8.6.0.tgz"
test "sha512-$(openssl dgst -sha512 -binary "$archive" | openssl base64 -A)" = \
  'sha512-kNgJHVR5t/2BYMa9Vhsj3cjy9z9IgNuniaJILB0fYQEYNoPyV3nYG22/KXfiHi5CAANFkwpMQBCOVVVf//ClVQ==' &&
  npm install --offline --ignore-scripts --legacy-peer-deps --no-audit --no-fund --prefix "$probe/runtime" "$archive"
WORKFLOW_CLAWO_PACKAGE="$probe/runtime/node_modules/@enderfga/claw-orchestrator" \
  python3 -B -m unittest discover -s tests/workflow -t . -p 'test_workflow*.py' -v
```

The integration tests use the per-run Unix socket, the pinned Clawo kernel and the real Judge CLI. The tests exercise repair routing for Data and Numerics, receipt and job recovery after a restart, and rejection of stale Final evidence. The Goal executor, TARGET bridge, BASE, and collector inputs are CPU fixtures in `tests/`. The separate Node write-denial test runs under the same UID. Neither test establishes production isolation. The automated suite does not run an Agent engine, production scheduler, GPU, or real TARGET training.

For Docker transfer, package a clean integration source tree. Exclude private run directories, tokens, local Node installations, existing evidence, and Agent state. After unpacking, install the pinned Clawo package and Python requirements in the container, then run the tests from the unpacked repository root. The tests create fresh Runtime records and freezes with paths local to that environment.
