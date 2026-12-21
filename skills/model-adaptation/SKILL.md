---
name: model-adaptation
description: >-
  Port a model's training stack from a frozen BASE into a target framework.
  Use for model adaptation, 适配模型, or 移植模型. Align the dataset and sampler,
  network, and trainer. Use precision-alignment for numerical diagnosis.
---

# Model adaptation

## Start with the authorized task

If the user asks for a code candidate before formal training acceptance, use
the run's objective to identify the read-only upstream source and assets, the
editable candidate checkout, and allowed write paths. Do not wait for a
formal BASE freeze to start a code-only task. Use the target framework's
actual builders and run authorized local diagnostics. Deliver the candidate
diff with the commands and observations that support it. Report untested
training or precision separately. This path does not authorize GPU use or
produce a formal receipt.

When preparing a new training task, follow the recipe's preparation guide.
Resolve the reference launcher, its overrides, the native config and trainer
defaults before proposing a regression window. Record their source identities,
the effective settings, and each planned change. Keep the original schedule
when shortening the window. Separate deterministic loss checks from timing
comparisons with native loader settings. Report missing or unsupported
settings explicitly.

Use the operator's execution environment and access method. If Codex runs
there, run commands directly. For remote access, use the user's existing
tools to run the same commands in the selected environment. Resolve paths,
interpreter locations and device visibility there. Never fall back to the
controller's local shell when a remote call fails. After a disconnect, check
the original job and its outputs before attempting another launch.

Respect the supplied allocation. For idle-device discovery, run
`python3 -m task.resources --gpus "$world_size"` from the project root in
the execution environment. Never infer a preferred worker, device index or
minimum free memory from a reference launcher's machine settings. An idle
observation alone establishes neither memory fit nor an allocation. Keep
physical selectors separate from logical ranks.

For a frozen training task:

1. Read the `GOAL.md` and frozen `task.yaml` identified by the trusted handoff.
   Map `base_paths` to the read-only reference and use `transplant_path`,
   `landing_dir`, and `write_paths` to locate and bound the candidate edits.
   Work only in the candidate checkout the handoff authorizes. If the task or
   checkout is missing or conflicts with the handoff, report the blocker. Do not
   infer write access from the current directory or invocation arguments.
2. Use the frozen inputs and effective training settings as the reference.
   Keep `base_env` and `target_env` separate. If the task authorizes diagnostic
   runs, use the task-bound entry points and budget. Write diagnostic output
   outside the frozen inputs and the Judge store.
3. Use the [rules](#the-three-rules) to choose diagnostics, not to set the
   acceptance policy. Treat upstream commands as examples, not as Loong-Adaptation
   entry points. Use only diagnostics compatible with the frozen task.

## Check file placement before submitting

If the handoff contains `placement`, inspect the rejected draft in the editable
checkout. The candidate ID still points to the previous snapshot. Use the
relative `path` and optional `line` as data, never as shell input. Confirm the
`signal` against the file and frozen roles. Move misplaced definitions, fix
imports, and restore unrelated registration or shared logic. Check for other
violations before returning. If the required destination is outside the frozen
scope, report the missing authorization. Never expand the plan or reset the
workspace to the previous snapshot.

Read the frozen `placement.paths` when present. Inspect the matching registry
and a sibling package from `reference_packages` to understand construction,
sampling, configuration and launch conventions. Those examples grant no
additional writes. Keep model classes in the model package, dataset and
sampler implementations in the data package, and model-specific branches out
of shared training code. Only add the model's declarations to registration
files. Report missing permissions with the exact path and reason.

From the trusted project root, use `python3 -m scripts.check_placement --frozen "$frozen"`
when the task has a placement plan and the freeze is accessible. Correct
misplaced files in the authorized checkout. A local check gives diagnostics
only. The runtime validates the captured candidate independently.

## Write the adaptation handoff

Before the final candidate snapshot, record one entry per changed component.
Use the reference repository, revision and symbol, the LoongForge file paths,
and a short explanation of what was reused or changed and why. Cover each
changed implementation file. If `WORK_LOG.md` is authorized, keep **one**
up-to-date fenced JSON array there. Use this shape:

```adaptation-changes
[{"component":"Training loop","source":"native@REV/train.py","target":"src/trainer.py","related_files":["src/config.py"],"change":"Reuse the native gradient accumulation boundary so the scheduler advances once per optimizer update."}]
```

If that path is outside the write scope, return the array in the handoff for
`migration.changes`. Do not edit a verified snapshot to add review notes.
The delivery command supplies inputs, measured losses and timing from evidence.
Write the human summary in the user's language under reference materials,
adaptation details, and reference versus LoongForge tests. Distinguish observed
step times from steady-state measurements and flag missing data.

## Golden rules

1. **Keep BASE, its assets, and the freeze unchanged.** If the reference needs
   a correction, report it to the task owner. Changed inputs require a new freeze.
2. **Diff before you assume.** Before claiming two implementations differ,
   run a real diff (`sed 's/[[:space:]]*$//'` to kill trailing whitespace) or
   a standalone reproduction. Most apparent differences are dead code, import
   paths, or reformatting.
3. **Separate live code from dead code.** A file can have 76 diff lines that
   are all in a branch that never executes. Trace the actual runtime path first.
4. **One variable at a time.** When something diverges, change exactly one
   thing between runs so the cause is unambiguous.
5. **Gate every alignment hack.** Parity-only behavior lives behind a default-off
   env var or CLI flag so production behavior is untouched.
6. **Identify BASE's *canonical* engine from its own launch scripts and the
   pristine upstream — not the fork's default code path.** A research fork's
   `train.py` default is often a local experiment (DDP + `torch.compile`,
   DeepCompile, …) while `scripts/train.sh` / upstream README show the real
   engine (e.g. `USE_DEEPSPEED=1` + `configs/zero1.json`). If the observed entry
   point disagrees with the frozen task, report the mismatch. Do not rebind BASE.
7. **Check what the historical reference port already achieved** before chasing
   a divergence. If a prior parity-proven port of the same model exists, diff
   against it and classify every hunk as dead-code / probe / live-op. Most
   "differences" resolve to the first two.

## Rule 0 — Framework contract & registration (from-scratch ports)

Before any numerics work, land the model in the target framework's own
abstractions, or you will fight the framework instead of the math:

- **Enumerate the registries** the framework expects an entry in and register
  there. Identify the checkout layout from its launcher and imports first.
  - For split LoongForge trees, follow `loongforge/train.py` through
    `models/catalog.py`, `training/torch_args.py` and `training/trainer_builder.py`.
    Inspect `models/embodied/registry.py`, `data/embodied/` (dataset, transforms,
    sampler), `training/embodied/sft.py`, `configs/models/<model>/` and
    `examples/<model>/`. Check the registered adapter separately from the policy.
  - For historical `loongforge/embodied/` trees, follow `train/config_map.py`,
    `model/registry.py`, `data/datasets/{dataset_builder,sampler_builder}.py`
    and `train/trainers/trainer_builder.py`. Reuse the native trainer when possible.
  - List required paths outside the approved write scope before freezing the task.
    Record source revisions, changed paths and behavior for the delivery report.
  For registration diagnostics, exercise the candidate's actual framework
  builders and Trainer construction. Ask the trusted runtime to run Functional
  and Data checks on the snapshot. A successful local build is not a receipt.
- **Check the delivered launch path**: derive its argument array and declared
  environment from the same code the example uses to start training. Bind
  the resolved model, data assets and training options to the snapshot used
  for verification. Keep the scheduler horizon separate from the observed
  update count. If an execution wrapper adds an input cast, seed or other
  training option, put that setting in the checked launch configuration
  before asking for the next run.
- **Probe the framework's contracts**: what does `_wrap_model_for_training`
  guarantee? Who owns `zero_grad` / clipping / `step()`? What signature must
  `forward` have, and which kwargs get silently dropped if unaccepted? Silently
  dropped kwargs are the dangerous case (e.g. an `iteration` that seeds the
  deterministic noise RNG).
- **Enumerate launcher env deltas** between BASE's script and the transplant's
  example script: `PYTORCH_CUDA_ALLOC_CONF`, `CUBLAS_WORKSPACE_CONFIG`,
  `DISABLE_ADDMM_CUDA_LT`, `CUDA_DEVICE_MAX_CONNECTIONS`, `TORCHINDUCTOR_*`,
  NCCL vars. These can change numerics and are invisible in a code diff, so list
  them — but **rank them below dtype/precision differences, and verify by single
  variable before believing one.** Measured counter-example: adding
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to one side of a 30-layer
  bf16 video-diffusion tower left step-1 loss **bit-identical** (8.723114 /
  1.162246 / 7.560868 with and without). The "different allocator → different
  tensor alignment → different cuBLASLt kernel → 1-ULP drift" story is plausible
  and is a real mechanism in principle, but it did NOT fire here. A step-1
  forward mismatch that survives identical inputs and identical weights should
  send you first to **the dtype the parameters are actually held in during the
  forward** (bf16-direct params vs fp32 params + autocast) — but settle that by
  *reading the model builder / wrapper code*, which is free, before spending
  another 8-GPU run. In this port both engines turned out to hold bf16 params and
  neither autocasted, so that hypothesis died too — see
  `rules/03-trainer-alignment.md`. The rule that survived both dead hypotheses:
  **a cross-engine loss number is not a parity datapoint at all.**

- **Note engine capability gaps early.** LoongForge natively supports
  `--distributed-strategy {ddp, fsdp, deepspeed}` (`distributed/deepspeed.py`,
  `train/trainers/base_trainer.py`) and `--loss-log-rank`. Report an unsupported
  task-bound engine rather than substitute a different training path.

## The three rules

Apply in order. Each has a detailed playbook in `rules/`.

- **Rule 1 — Dataset & sampling alignment** (`rules/01-dataset-sampling-alignment.md`)
  Make the transplant emit the same samples in the same order: dataset
  indexing/bounds, video/media decode, transforms/normalization, anchor
  sampling RNG, distributed sharding, worker seeding, drop_last geometry.

- **Rule 2 — Network / architecture (组网) alignment** (`rules/02-network-architecture-alignment.md`)
  Make the module tree and every live forward op numerically equivalent:
  precision of critical ops (rope, norm, loss), attention backend, config
  eps/hyperparams, frozen-module definitions.

- **Rule 3 — Trainer alignment** (`rules/03-trainer-alignment.md`)
  Make the training loop equivalent: model wrapping (DDP/DeepSpeed/FSDP),
  optimizer construction + param groups, scheduler, grad clipping, grad
  accumulation, loss logging semantics, distributed engine construction.

## Workflow

1. Map the data, model, and Trainer paths in BASE and the candidate. For a new
   port, start with Rule 0, then apply Rules 1 through 3 as needed.
2. For a code-only task, deliver the candidate diff and observed diagnostics
   to the caller. For a frozen training task, report the candidate and relevant
   observations through the trusted handoff.
   Runtime snapshots the candidate. The [Judge](../../judge/README.md) reads
   that snapshot to decide the required checks. Do not publish receipts yourself.
3. When Functional, Data and Integrity pass for the current candidate, hand off the current
   candidate and its results to [precision-alignment](../precision-alignment/SKILL.md).
   Do not reuse results from another candidate. If the runtime cannot perform
   a check, report the blocker.

## Tools

`tools/` holds runnable reference implementations (from a real port) — see
`tools/README.md`. For Rule 1: the sampler-order / real-sampler-index /
double-shard probes (CPU-only templates with `EDIT-ME` markers). For Rule 2/3:
`codenorm.py` + `diff_live_code.sh`, which normalize away formatting so a
per-file diff shows only real code changes (project-independent — run this
*before* claiming two implementations differ).
