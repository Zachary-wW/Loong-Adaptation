# GigaBrain CPU smoke

Run from the repository root with Python, PyYAML, Node.js 22, Git, and the
installed Clawo 8.6.0 package. Set `CLAWO_PACKAGE` to the absolute package path.
Use a fresh output directory for each run.

```sh
python3 -B -m tests.workflow.gigabrain_cpu_smoke \
  --clawo-package "$CLAWO_PACKAGE" --output runs/gigabrain-control
```

The control uses a deterministic Codex app-server stub. Appending
`--codex "$(command -v codex)"` to a fresh run switches the placement repair
to the installed Codex app-server with `gpt-6.2-sol` and reasoning effort
`high`. That topology uses trusted Python for preparation and export. The
launcher permits one app-server process per run. Codex uses the operator's
existing CLI authentication and native Goal session storage.

## Single staged live smoke

Use this instead of the repair-only live run when measuring parent Agent
preparation and report generation. Start from a fresh output directory.

```sh
export SMOKE_RUN="$PWD/runs/gigabrain-live"
python3 -B -m tests.workflow.gigabrain_cpu_smoke --stage-only \
  --clawo-package "$CLAWO_PACKAGE" --output "$SMOKE_RUN"
```

Give the parent Codex the prompt below in one bounded invocation. Keep the
parent workspace under `preparation/`. The operator owns `inputs/`,
`source/`, the Workflow, and Judge evidence. From the same repository root
in a second terminal, run the operator command once when
`preparation/ready` exists. Clawo launches the native placement-repair Goal
from that terminal, so the parent's tool sandbox can keep network access off.

```sh
test -f "$SMOKE_RUN/preparation/ready" &&
  python3 -B -m tests.workflow.gigabrain_cpu_smoke --prepared \
    --clawo-package "$CLAWO_PACKAGE" --output "$SMOKE_RUN" \
    --codex "$(command -v codex)"
```

For the parent command below, Perl supplies a wall-clock limit on macOS.
The model and app-server each use the operator's existing authentication.
The Clawo Workflow has its own 120-second wall budget and one placement
repair. The parent log and `repair-handoff.json` record the observed phases.

```sh
/usr/bin/perl -e 'alarm shift; exec @ARGV' 240 "$(command -v codex)" exec \
  --sandbox workspace-write --skip-git-repo-check --ephemeral --json \
  -C "$SMOKE_RUN/preparation" -m gpt-6.2-sol \
  -c 'model_reasoning_effort="high"' -c 'approval_policy="never"' \
  -c 'sandbox_workspace_write.network_access=false' \
  -c 'sandbox_workspace_write.writable_roots=[]' \
  -c 'sandbox_workspace_write.exclude_slash_tmp=true' \
  -c 'sandbox_workspace_write.exclude_tmpdir_env_var=true' \
  -c 'features.multi_agent=false' \
  - >"$SMOKE_RUN/parent.jsonl" <<'PROMPT'
Complete the preparation and report phases of this synthetic GigaBrain CPU smoke.
Your working directory is preparation/. Set run to its absolute parent. Treat
inputs/ and source/ as read-only operator files. Write under preparation/ only.

Use python3 -B -m zipfile -c to build preparation/offline-score.zip from
inputs/cpu_score.py. Work from source/. Prepend the absolute simulator directory
recorded in inputs/gpu-bin to PATH so Task uses the simulated GPU inventory. Set
TMPDIR to preparation/ and unset GPU_ROWS and GPU_UUIDS. Run these existing CLIs with absolute paths:

- goal inspect --input inputs/owner.json --output preparation/inspection
- goal formulate --inspection preparation/inspection --analysis
  inputs/approved-analysis.json --output preparation/formulated
- task prepare --task preparation/formulated/task.yaml --output preparation/frozen
- task verify --frozen preparation/frozen

The approved analysis selects the BASE configuration if inspection asks which
config to use. Stop on an error. After successful verification, create
preparation/ready. The operator then runs one formal Workflow with CPU stubs
and its own Clawo placement-repair Goal. Wait up to 135 seconds for the
operator's executable export.sh to appear at the run root. Execute it once.
Read preparation/delivery/report/adaptation-report.md and report its publication
and READY/BLOCKED status. Keep the synthetic CPU provenance in your result.
Do not start Workflow yourself, install packages, run training, or use the network.
PROMPT
```

The default report is `delivery/report/adaptation-report.md`. The staged
report is `preparation/delivery/report/adaptation-report.md`. Both contain
synthetic BASE and TARGET observations. The protocol uses formal TARGET
receipts to exercise the real state transitions and delivery linkage on CPU.
This topology supplies no evidence of actual GigaBrain training, GPU
availability, or deployed role isolation.
