---
name: precision-alignment
description: >-
  Diagnose training differences between a frozen BASE and a functionally adapted
  candidate. Use for precision alignment, 精度对齐, loss or gradient mismatch,
  or locating the first divergent optimizer step. Compare inputs, forward and loss, then
  backward and optimizer behavior under the task's frozen comparison rules.
---

# Precision alignment

## Start with the frozen task

1. Read `GOAL.md` and frozen `task.yaml` from the trusted handoff. Use the
   authorized candidate checkout and `write_paths`. If the binding is missing
   or conflicts with the handoff, report the blocker. Do not change BASE, its
   assets, or the freeze.
2. Use the frozen sample order, metric semantics, rank or aggregation, step
   window, comparison rule, and BASE and TARGET repetition counts. Reuse the
   frozen BASE evidence. Do not add runs, substitute metrics, or change the
   threshold to obtain a pass. Report missing or incomparable evidence to the
   task owner. Changed inputs or rules require a new freeze.
3. If the task authorizes diagnostic runs, use the bound `base_env` and
   `target_env` separately. Stay within the approved wall time, GPU, and repair
   budgets. Keep debug outputs out of the freeze and the Judge store.

The rules and tools below are diagnostic references. Their examples of bitwise
agreement, noise bands, capture points, and extra runs do not set acceptance
criteria. Treat upstream commands as examples, not as Loong-Adaptation entry
points. Use only the probes that are relevant and authorized by the task.

## Golden rules

1. **One variable at a time.** Every parity experiment changes exactly one
   thing between the base run and the trans run. If two things differ, the
   result is uninterpretable — you will chase ghosts.
2. **Gate all parity behavior behind default-off flags.** Every alignment hack
   (fixed seeds, LR step-0 reset, rank0-local logging, grad probes) lives
   behind an env var or CLI flag that is inert by default, so the production
   path is byte-unchanged.
3. **Compare apples to apples.** The #1 false alarm is a *measurement*
   mismatch, not a *math* mismatch (rank0-local vs all-reduce-mean loss,
   scheduler-LR vs optimizer-LR, pre- vs post-reduce grad). Fix the yardstick
   before blaming the model.
4. **Measure spread only when the task calls for it.** Multiple observations
   can separate rounding noise from systematic drift. For example, in a past
   distributed run, two BASE observations spanned `3.0e-5` for one loss. Four
   candidate observations spanned `1.0e-4` and contained the BASE band. That
   result explains why a narrow sample can mislead. It does not define a pass
   criterion or a repetition count for another task.
5. **Don't dismiss a small delta as noise.** A 0.3% step-1 delta with fixed
   seeds is a real seed of divergence (an extra token, a norm eps, a rope
   cast) — hunt it. "Noise" is only noise once you've measured the band.
6. **Read full-precision numbers, not the stdout log.** Reference repos often
   print 4 decimals (`Video: 0.3775`), which cannot distinguish a 3e-5 band from
   a 2e-4 divergence. Pull fp32 values out of the reporting backend — for
   tensorboard use `tools/read_tb.py`. Also note that an fp32-logged scalar
   agreeing "bit-exactly" only proves ~6e-8 relative agreement; it does not
   prove the bf16 activations were identical.
7. **Verify the probe's own coverage count matches.** Any per-parameter probe
   should report which tensors it measured and how many. If the sets differ,
   matching gradient norms do not establish comparable coverage.

## The three rules

Check inputs before diagnosing the forward pass. Check the forward pass before
inspecting the update.

- **Rule 1 — Training input alignment** (`rules/01-input-alignment.md`)
  Prove both sides feed the model the *same* tensors at step k: data anchor
  seed, per-step flow-matching / noise RNG, VLM prompt source, worker seeding,
  standalone dataloader checksum.

- **Rule 2 — Forward / loss alignment** (`rules/02-forward-loss-alignment.md`)
  Localize a forward difference with per-channel losses, matching capture
  points, and live-code diffs. Use the task's rank and aggregation semantics.

- **Rule 3 — Backward / optimizer alignment** (`rules/03-backward-optimizer-alignment.md`)
  Localize update differences in gradients, clipping, effective LR, optimizer
  state, or Scheduler order. Compare ZeRO settings if the task uses DeepSpeed.

## Workflow

1. Read the [Judge](../../judge/README.md) results for the current immutable
   candidate. If a required check has no result, submit the candidate through
   the trusted handoff for verification. Address Functional and Data failures
   before Numerics. Do not substitute a local check for a receipt.
2. For a comparable Numerics failure, select a diagnostic from the earliest
   difference:
   - Inputs or RNG differ: use [Rule 1](rules/01-input-alignment.md).
   - Inputs match but the first forward or loss differs: use
     [Rule 2](rules/02-forward-loss-alignment.md) to compare weights, dtype,
     and activations.
   - The first forward matches but gradients or later steps differ: use
     [Rule 3](rules/03-backward-optimizer-alignment.md) to check optimizer
     state, effective LR, and Scheduler order.
3. Make one candidate change per hypothesis and keep debug probes off by
   default. Submit the revised candidate through the trusted handoff for new
   checks. Stop if the budget is exhausted or the check path is unavailable.
   The Judge and Clawo Contract decide acceptance. A diagnostic run or Agent
   report does not count as a pass.

## Tools

`tools/` holds reference implementations from a real port — see
`tools/README.md`. Runnable scripts: the standalone dataloader checksums
(Rule 1), the WPROBE dump differ, the effective ds-config diff (Rule 3), and
the fp32 tensorboard reader. Paste-in snippets (a gated probe
must live inside the model/trainer it measures): `weight_probe_snippet.py`
(WPROBE — weights + param storage dtype), `activation_probe_snippet.py`
(VPROBE2 — locate the first divergent op), `grad_probe_snippet.py` (GRAD_PROBE —
pre-reduce local grad norms). Most are project-specific templates with `EDIT-ME`
markers.

On a step-1 mismatch use them in this order: batch checksum → `WPROBE` +
`diff_weight_probe.py` → `VPROBE2` bisect → `GRAD_PROBE`. An activation bisect
run over unproven inputs or unproven weights only re-discovers that the
inputs/weights differ.

## Diagnostic run safeguards

- A training process can still hold its GPUs after the last checkpoint. Use the
  task runtime or launcher to verify exit and release resources. Cancel only an
  attempt that the runtime identifies as yours, not processes selected by a name
  pattern or an unverified host PID.
- Keep checkpoints, logs, and temporary probes outside the frozen inputs. Use
  absolute working and output paths. If BASE evidence is missing, report it.
  Do not synthesize a baseline or rerun BASE without the task owner's approval.
- Prefer the framework's existing options to new environment flags. Expose only
  the diagnostic settings that are authorized by the task.

## Example: loss first differs on step 2

Compare the earliest divergent step and the quantity that first differs.

- If inputs and the first forward agree, start with the preceding update.
  Inspect its gradients, effective LR, and optimizer state with Rule 3.
- If the first loss already differs, check inputs with Rule 1, then inspect
  the forward pass with Rule 2.

In the Motus port, step 1 matched, but step 2 video loss was 1.29 versus 0.37.
The candidate's `LambdaLR` applied an LR of about zero at step 0. Checking the
update exposed the cause.
