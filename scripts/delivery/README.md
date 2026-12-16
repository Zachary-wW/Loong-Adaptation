# Delivery replay

`delivery` turns an existing frozen Task record, protected TARGET record,
Judge run and candidate patch into a portable review directory. It is a common
Loong-Adaptation component. It contains no model names, recipe imports, collector
launches or training branches.

The replay reads data files only. It never imports or executes code from the
bundle and never starts a process that can select a GPU. Patch linkage is
opt-in and runs `git apply` in a disposable copy without executing candidate
code.

## CLI

Discover one matching evidence chain inside a bundle:

```sh
python3 -m scripts.delivery replay \
  --bundle ARCHIVE_ROOT \
  --metadata REVIEW_METADATA.json \
  --output NEW_DELIVERY_DIR
```

Use explicit source paths:

```sh
python3 -m scripts.delivery export \
  --frozen FROZEN_DIR \
  --target TARGET_DIR \
  --judge-run JUDGE_RUN_DIR \
  --patch CANDIDATE.patch \
  --baseline INITIAL_TARGET_SNAPSHOT \
  --snapshot CANDIDATE_SNAPSHOT \
  --metadata REVIEW_METADATA.json \
  --output NEW_DELIVERY_DIR
```

`--snapshot DIR` verifies a complete current candidate snapshot against both
the TARGET candidate fingerprint and the Judge snapshot digest.
Use the initial LoongForge snapshot from
`JUDGE_RUN_DIR/snapshots/c-<baseline_snapshot_digest>/` for `--baseline`.
The digest comes from the receipt-bound Judge run. Export checks the initial
copy before applying the patch with a sanitized Git environment. It compares
paths, contents and executable bits after normalizing protected snapshot modes.
Older runs without this binding remain replayable and cannot reach `READY`. `--now ISO8601` is available for
deterministic freshness checks.

The output directory must not exist. Inputs are outside the output. All output
is written into a sibling staging directory and atomically renamed only after
every file and manifest entry has been written.

Exit codes:

| Code | Meaning |
| ---: | --- |
| `0` | The delivery directory was published. Read `status` on stdout or `status.state` in `report/adaptation-report.json`. |
| `2` | Invalid, missing, tampered or mismatched input. No output is published. |

Publication and readiness are separate. A successful report may be
`BLOCKED`, which means the input was valid enough to replay and publish but
the evidence is insufficient for a ready delivery.

## Accepted bundle layout

Automatic discovery scans without following symlinks. It selects one triple
whose contents agree:

1. `run.json` names the TARGET `record_sha256` and freeze digest.
2. `target-record.json` matches that TARGET digest and freeze digest.
3. `freeze.json` matches the freeze digest.

An optional `delivery-bundle.json` removes discovery ambiguity:

```json
{
  "schema_version": "1",
  "frozen": "formal/base-v5",
  "target": "formal/target-formal-v8b",
  "judge_run": "formal/judge-v8/runs/run-1",
  "patch": "agent/candidate.patch",
  "metadata": "review-metadata.json",
  "snapshot": "candidate"
}
```

Paths are relative to the bundle root. `snapshot` and `metadata` are optional. Supply the initial TARGET tree separately with `--baseline`. The bundle manifest has no `baseline` field.

## Reader-facing report

Both `export` and `replay` write the same `report/adaptation-report.md`.
Open it first. The three sections cover frozen inputs, the LoongForge changes
by component, and reference versus LoongForge tests. Detailed receipts,
digests, reproduction instructions and exact values stay in the JSON, manifest
and loss CSV. `changes.md` lists all files and delivery blockers.

The delivery command runs separately from Workflow. It reads change descriptions
from `migration.changes` or, when absent, from one `adaptation-changes` JSON
block in the verified candidate snapshot's `WORK_LOG.md`. The latter is the
array used by the model-adaptation skill. The optional `component` names a
section and `related_files` groups additional paths. Every named path must
exist in the actual patch. Missing explanations are explicitly listed. Review
text cannot override training evidence or acceptance.

### Timing from existing logs

For zero-based runs with equal repetition counts the delivery command checks
`baseline/run-NNN/` under the freeze and `numerics/run-NNN/` under TARGET
for `train.log`, `stderr.log` and `stdout.log`. It recognizes one-based
`Step[i/n]` rows with time in seconds and global speed, and `iteration i/n`
rows with milliseconds, per-device throughput and global batch size. Each run
must contain a complete ordered sequence. Rates and times must agree within
printed precision. Conflicting complete logs or unpaired windows do not produce
a comparison. The report derives global samples/s from batch and time, retains
the first step and excludes total process time. Log digests and observations
are recorded in `log_timing` and the source manifest. These observations are
advisory, even when a log is outside the original Judge artifact set.
Explicit paired performance measurements take precedence in the report.
A missing steady-state measurement stays `performance.status = NOT_RUN`.

## Review metadata

All fields are optional except `schema_version` when the file is supplied.
Unknown fields are rejected so typos cannot silently alter the report.

```json
{
  "schema_version": "1",
  "title": "Short report title",
  "summary": "What was delivered and what the archived evidence proves.",
  "migration": {
    "status": "documented",
    "notes": ["Source versions and adaptation decisions."]
  },
  "history": [
    {
      "date": "YYYY-MM-DD",
      "title": "Historical event",
      "status": "PASS",
      "details": "What happened, with limits stated."
    }
  ],
  "limitations": ["Known evidence or coverage limitation."],
  "references": [
    {"label": "Source archive", "path": "relative/to/bundle/file"},
    {"label": "Review", "url": "https://example.invalid/review"}
  ],
  "reproduction": {
    "prerequisites": ["Required source, assets, environment and budget."],
    "steps": ["Bind a fresh run directory and reproduce the evidence."],
    "commands": ["python3 -m task --help"],
    "warnings": ["Archived replay is not a new formal acceptance."]
  },
  "verification": {
    "tests": [
      {
        "name": "Core checks",
        "command": "./scripts/test.sh core",
        "status": "PASS",
        "evidence": "relative/path/if/available"
      }
    ]
  }
}
```

Local reference paths resolve from the bundle root in `replay` mode, otherwise
from the metadata file's directory. Omit `sha256` or supply the actual 64-character lowercase hex digest. Declared digests are checked. Commands are
rendered as review text and are never run.

### Reference code and change mapping

Populate `migration.changes` with the native revision and source path, the exact
file in the candidate patch, and the behavior changed or reused. A target absent
from the patch is rejected. Source revisions are supplied by the reviewer.
Link their manifests in `references` and include test commands and evidence in
`verification.tests`. The PR summary links to the full mapping, checks and
loss rows. Missing references, performance or tests remain visible.

```json
{"changes":[{"source":"native@REV/train.py","target":"src/trainer.py","change":"Keep the native optimizer schedule."}]}
```

### Optional paired training performance

Use a separate run with owner-approved resources. Capture the same optimizer
window on BASE and TARGET. Include data fetch, all microbatches, backward,
optimizer update and scheduler. Each rank records the entire warmup and
measured window, in order. Align all ranks at the start of the window.
Use the same timing boundaries and device synchronization on both sides.
For example, in an instrumented training loop with the rank's device selected:

```python
from scripts.delivery.performance import StepRecorder

recorder = StepRecorder(torch.cuda.synchronize, torch.cuda.reset_peak_memory_stats,
                        torch.cuda.max_memory_allocated)
for step in range(warmup_steps + measured_steps):
    with recorder.step():
        train_one_optimizer_step()
# Save recorder.samples for this rank after the loop.
```

Include a `performance` object in review metadata. Copy `candidate_id` and
`contract_digest` from the corresponding report's `evidence`. Supply `base` and
`target` separately, each with its own observed `workload` and `runs`. The
following single-rank illustration shows **one side** with artificial numbers.
Replace the digest with the SHA-256 of the actual sample sequence for the window.

```json
{
  "workload": {
    "hardware": "device model and topology", "parallelism": "fsdp",
    "world_size": 1, "precision": "fp32", "global_batch": 1, "seed": 7,
    "sample_plan_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "warmup_steps": 1, "measured_steps": 2
  },
  "runs": [{"0": [
    {"ns": 800000000, "peak_bytes": 4294967296},
    {"ns": 200000000, "peak_bytes": 2147483648},
    {"ns": 220000000, "peak_bytes": 2147483648}
  ]}]
}
```

Use a representative steady-state window and repeated runs for decisions.
The importer checks for matching workloads and repetition counts, complete
rank coverage, positive measurements, at least one warmup step and two timed
steps. The global batch is world size × microbatch × accumulation for data
parallel runs. Each step uses the slowest rank. Throughput divides total samples
by summed durations. p50 is the median, p95 uses nearest rank, and memory is the
maximum allocated bytes across ranks and measured steps in GiB. The summary
compares medians of run metrics, using `100 × (TARGET / BASE − 1)`. Individual
windows remain in the report JSON. Performance data is operator-reported and
cannot change Judge acceptance. No regression threshold is assumed.

## Output contract

```text
evidence/manifest.json
report/adaptation-report.md
report/adaptation-report.json
report/loss-comparison.csv
report/loss-comparison.svg
code/adaptation.patch
changes.md
pr-description.md
```

The manifest binds every source file used by the replay and every output except
itself. A file cannot contain its own SHA-256. Verify the manifest's
`artifact_set_sha256`, then record the manifest file digest externally.

## Status meanings

`historical_acceptance: PASS` means the archived TARGET bytes, task-defined numeric
comparison and active Judge receipt chain agree with the frozen identities when
replayed. It does not mean training was rerun.

`current_acceptance: NOT_PROVEN` means this command did not establish a new
live acceptance on the current source tree and environment. A historical PASS
must not be presented as current formal acceptance.

`READY` requires an internally complete archived chain, no missing frozen
records or external source bindings, active receipt attempts, a patch inside
the frozen write policy, no secret hit, no patch-quality blocker, a verified
candidate snapshot, and a verified initial TARGET tree -> patch application -> snapshot
linkage. Metadata test claims cannot satisfy those checks. A missing snapshot
or unproven patch-to-candidate linkage is a blocker, never an upgraded claim.
