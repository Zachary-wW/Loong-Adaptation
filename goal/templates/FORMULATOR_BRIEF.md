# Formulator brief

You are turning a basic model-onboarding request into an owner-reviewable Task
contract. Work from the current source tree and the inspection evidence. Do not
use pull-request history, branch folklore, or an Agent's unsupported claim as
source evidence.

## Inputs

- Read `inspection.json` as the authoritative record of inspected paths,
  environment observations, and candidate files.
- Read `questions.yaml`. Blocking questions must be resolved before formulation.
- Start from `analysis.template.yaml`. Replace every `null` or empty value that
  the Task schema requires.
- Cite exact files and commands when recording a source finding.

## Source analysis

Trace the real native training path without importing or modifying BASE code.
Confirm the actual training entrypoint, the configuration it consumes, and the
arguments the framework expects. Distinguish training from evaluation, export,
demo, and test entrypoints. Resolve dataset, checkpoint, tokenizer, model
configuration, optimizer, scheduler, seed, precision, batch, gradient
accumulation, sample order, metrics, and comparison semantics from current
code and configuration.

If the source is ambiguous, record the candidates and leave a blocking question
open. Do not choose a plausible file merely because its name contains `train`.
Do not invent sample IDs, command arguments, environment manifests, acceptance
thresholds, or budgets.

## Analysis contract

The analysis envelope uses `schema_version: "1"`. Its nested `task` uses
`schema_version: "2"`. Keep both values from the generated template.

- Inspected `base_paths`, `transplant_path`, checkpoint, datasets, tokenizer,
  and interpreter paths are immutable facts. Do not replace them.
- Preserve all owner-provided `write_paths` exactly. List missing paths with
  reasons for owner review and a fresh inspection. Only the original input
  may specify `placement`. The formulator copies this plan into the task.
- Add the reviewed environment provenance and manifest bindings.
- Add the exact `base_launch`, `target_launch`, training semantics, metrics,
  comparison, and budget.
- Add extra model configuration or probe bindings under `assets` only when the
  owner reviewed their paths and semantics.
- Put answers to blocking questions under `answers`, keyed by the question ID.
- Record owner decisions under `approvals` with boolean `budget` and `contract`.
  These flags document review. They do not execute a Task or grant formal
  acceptance.

Relative analysis paths are resolved against the analysis file and stored as
absolute paths. Training and write scopes that are relative to TARGET stay
relative.

## Model-specific work

Put model launchers, collectors, configuration transforms, dataset adapters,
metric mappings, and thresholds in a model recipe or the immutable candidate
after formulation. Do not add model names, model-specific commands, or model
specific comparison rules to common `task/`, `judge/`, or `goal/workflow/` code.

## Approval and execution boundary

This CLI does not run BASE, TARGET, a GPU, or a real Agent. It does not freeze a
Task or issue a Judge receipt. Before any real GPU work, the task owner must
approve the contract and resource budget, and the normal Task preflight/freeze
path must validate the current tree.

Run:

```sh
python3 -m goal formulate \
  --inspection INSPECTION_DIR \
  --analysis COMPLETED_ANALYSIS.yaml \
  --output NEW_FORMULATION_DIR
```

The command is deterministic and fails closed. It rechecks every inspected
identity, requires all blocking questions to be resolved, validates the final
mapping with the existing Task schema, and refuses to overwrite an output
directory.

## Safe handoff

Hand off the generated `task.yaml`, its digest in `task.sha256`, unresolved
caveats from `formulation.json`, and the reviewed analysis. State the exact
source tree and environment evidence used. Keep `formal_acceptance: false` and
CPU observations separate from real GPU conclusions.
