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
