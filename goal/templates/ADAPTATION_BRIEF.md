# Adaptation brief

Use the generated `task.yaml` as the starting contract for model adaptation.
Treat `formulation.json` as preparation metadata. Owner review, Task preflight,
freeze, Runtime binding, and independent Judge receipts remain separate steps.

## Contract and permissions

- Read the current Task contract, the selected evidence-kind rules, and the
  authorized `landing_dir` and `write_paths`.
- Check each planned edit against `placement.paths` when present. Keep registry
  changes limited to registration and use sibling packages only as examples.
  From the project root, run `python3 -m scripts.check_placement --frozen "$frozen"`
  before submitting the draft when the freeze is available.
- Treat BASE sources, assets, environments, manifests, frozen records, Judge
  receipts, and credentials as read-only.
- Confirm the contract and GPU budget with the owner before any real GPU
  launch. CPU fixtures and source inspection do not establish GPU behavior,
  TARGET equivalence, or formal acceptance.
- Use the current source tree. Do not rely on pull-request history as a
  substitute for reading the entrypoint and configuration that will run.

## Model-specific implementation

Create launchers, collectors, configuration transforms, dataset adapters,
sampling probes, and metric mappings inside the authorized model recipe or
candidate snapshot. Record the exact native entrypoint, effective config,
argument construction, environment variables, data/checkpoint/tokenizer
versions, sample order, and metric semantics.

Keep model-specific branches out of common Task, Judge, and Workflow code. A
generic interface may load a recipe by configuration. It must not select a
model by name or embed one model's thresholds.

## Execution and recovery

Run candidate work only through the approved launcher and resource contract.
Persist a stable submission key before a GPU submission. On resume, query the
existing job and reattach, collect, or block. Never submit a duplicate merely
because local state is missing. After timeout or cancellation, confirm process
exit and resource release before another attempt.

Keep current evidence bound to the current candidate. Do not carry a PASS from
an older snapshot into a changed candidate. Preserve failed attempts and raw
artifacts while creating a new attempt for a new logical try.

## Safe handoff

Provide the next operator or session with:

- Task contract digest and frozen-run path.
- Candidate path, commit or tree digest, and effective launch configuration.
- Implemented model-specific files and their purpose.
- Current check status, raw evidence locations, attempt and job identities.
- Remaining blockers, unresolved semantic questions, and remaining budget.
- Exact commands used for CPU checks and any approved real run.

State explicitly when work is incomplete, when only CPU fixtures ran, and when
formal acceptance has not been issued.
