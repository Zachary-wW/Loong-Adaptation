# Prepare the GigaBrain 0.7 BASE task

Use this procedure in a prepared Docker or training environment to bind the original A2D training recipe to a new task. Verify the source archive SHA-256 before unpacking it. Run from the source root and mount source and assets read-only. The [recipe runbook](README.md) contains shared setup and TARGET capture requirements.

## Get the owner inputs

1. Create a fresh run directory outside the source, environment, asset, and TARGET roots. Save the strict ten-key `owner-input.yaml` in the run directory. Use the paths and format in the [container setup](README.md#在容器内准备运行). Keep `scope: all` in the owner input. The generated task uses `scope: train`.
2. Use the prepared BASE Python environment and the owner-approved window. The native launcher is discovered in the reference checkout. Pass `--launcher "$launcher"` for an external script. Without a matching launcher, only the native Python config defaults apply. Confirm the source paths and digests before using the output.
3. Supply the approved BASE and TARGET repetition counts separately. The BASE cap remains two attempts, two allocated GPU-hours and 7,200 wall seconds. Each BASE timeout is at most 3,600 seconds and is shortened to fit the GPU-hour cap for the selected world size and repetitions.

```sh
"$base_python" -B recipes/giga-brain07/prepare_config.py \
  --task "$run/owner-input.yaml" --output "$run/plans" --steps "$steps"
approved_config="$run/plans/precision.json"
```

The planner reads the A2D launcher, Python config and trainer seed statically. It supports explicit shell exports with literal settings and default expansions for `GB0_BATCH_SIZE`, `GB0_MAX_STEPS` and `GB0_AC_N`. Pass an intentional environment override with `--set NAME=VALUE`. Asset paths come from the owner input. The planner never runs the launcher. The parser rejects shell control flow, unexported assignments and unsets of these settings. Inspect unsupported logic manually before selecting a verified configuration.

The planner checks the precision plan before writing any of the four JSON files. The CPU sampler and task binder also validate externally supplied JSON. Explicit process counts and world sizes must agree with the original device list. An intentional `--world-size` change updates each declared count while preserving the reference settings in `reference.json`. Explicit FSDP options must match the FSDP2 launcher. The sampler seed must agree with the training seed, and activation checkpointing requires a supported layer pattern.

- `reference.json` records resolved training settings. `audit.json` records source hashes, changes and the number of steps past LR warmup.
- `precision.json` disables worker processes, worker prefetch and image augmentation and requests the final checkpoint. It is the input to CPU sample collection and formal precision binding. Currently supported settings include single-node FSDP2, FP32, one backward per update, AdamW and WarmupCosineScheduler.
- `performance.json` keeps native loader and augmentation behavior. Use it to plan matched BASE and TARGET runs. Compare throughput and step time from equivalent log intervals, excluding startup, warmup and checkpoint I/O. A short CPU window supplies no performance evidence.
- Omitting `--steps` keeps the full training window. Shortening it leaves the scheduler unchanged. Use `--world-size` or `--batch-size` only for an explicit variant. Review the recorded changes and regenerate the sample plan for that variant.

Use [GPU discovery](../../task/README.md#discover-idle-gpus) to obtain a sized allocation matching the planned world size. For a preassigned worker, replace `--allocation` with `--devices "$allocated_indices" --min-free-memory-mib "$minimum_mib"`. The indices are comma-separated in rank order. Never use GPU ordinals from the reference script as a resource reservation.

### Plan a native rebuild for shared weights

If the native Trainer reports that the PaliGemma head and embedding weights are not tied, add `--explicit-next-token-prediction` to the planner command and choose a fresh output directory. The option requires `models` to contain only `pretrained`, with the exact owner checkpoint path. That checkpoint must contain a regular `config.json` with an explicit JSON boolean `true` for `enable_next_token_prediction`. The planner rejects symlinked config files, duplicate JSON keys, and unverified values before it writes the plans.

The planner adds `models.enable_next_token_prediction` to `precision.json` and `performance.json`. `reference.json` still records the original settings. `audit.json` records the resolved checkpoint config path and SHA-256 under `sources_sha256`, the override under `changes`, and the reason under `override_reasons`.

The extra key selects the native Trainer's `process_model` path. The Trainer rebuilds the model and copies the checkpoint weights into the new parameters so the head and embeddings share storage. The rebuild uses additional memory and consumes initialization RNG. The native copy can retain initialized values when tensor shapes differ. Check weight keys, shapes, and values for the confirmed checkpoint.

Have the task owner confirm the derived config and checkpoint digest before using the new input. Verify the checkpoint config against the audit and keep the checkpoint read-only. Collect a new sample plan, bind a new task, and run Prepare into a fresh freeze directory after GPU authorization. During the authorized run, recheck pre-forward RNG, the actual first batch's sample IDs and input tensors, the scalar passed to backward, and optimizer updates.

## Check the CPU path and bind the task

Run the CPU fixture suite in the container. This command does not request a GPU or run official training:

```sh
set -eu
for test_file in test_prepare_config.py test_giga07_sample_plan.py test_native_giga07.py test_stage_binding.py test_target_collector.py; do
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
    "$base_python" -B -m unittest discover -s recipes/giga-brain07/tests -p "$test_file" -q
done
```

The shared Task, Judge and Workflow checks are outside this recipe loop. Run `./scripts/test.sh` from the repository root for the full CPU suite.

Run the CPU planner and binder with the approved inputs. The planner builds the native loader and reads a full microbatch for each rank at every optimizer step, in native whole-batch sharding order. It does not build a model, call training, or use CUDA. The binder checks the plan against the config and input fingerprints. It copies the plan and approved config bytes into the content-addressed probe stage. The native config loads the staged FAST and norm stats. The original approved config is bound separately as provenance.

```sh
CUDA_VISIBLE_DEVICES= PYTHONPATH= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  "$base_python" -B recipes/giga-brain07/collect_sample_plan.py \
    --task "$run/owner-input.yaml" --config "$approved_config" \
    --steps "$steps" --output "$run/sample-plan.json"

PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  "$base_python" -B recipes/giga-brain07/stage_binding.py \
    --task "$run/owner-input.yaml" --config "$approved_config" \
    --steps "$steps" --base-repetitions "$base_repetitions" \
    --target-repetitions "$target_repetitions" --sample-plan "$run/sample-plan.json" \
    --allocation "$run/allocation.json" \
    --docker-root "$run/docker-stage" --output "$run/task.yaml"
```

Expect `SAMPLE_PLAN_WRITTEN` and `BOUND_TASK_WRITTEN`. If the CUDA toolkit lives outside `/usr/local/cuda`, pass `--cuda-include` to the binder. The binder checks toolkit files but does not start CUDA. On an error, stop and keep the logs. Do not substitute fixture IDs or reuse a partial stage.

The sampler sets `OMP_NUM_THREADS` and `MKL_NUM_THREADS` before importing native code. Both use the native FSDP2 launcher's two threads per process. The binder records these settings in `base_launch.env`, and the staged launcher passes the same count to Accelerate via `--num_cpu_threads_per_process`. The TARGET collector reads the frozen settings.

## Stop for GPU authorization

CPU checks do not establish the official BASE result. Before the first GPU run, inspect the container's native sources and config. Check all ranks’ sampler setup, native `cur_step - 1` at backward, the scalar passed to backward as `total_loss`, the post-call optimizer skip flag, scheduler progress and zero-grad order, and the attempt-local checkpoint policy. On the authorized run, confirm that FSDP2 delivers the same first-window IDs as the CPU planner. The CPU doubles test these assumptions but cannot confirm the installed upstream behavior.

Run the [preflight check](README.md#检查已绑定的任务). After approval, use [Task prepare](../../task/README.md) with the same bound task and fresh freeze destination. Do not add a separate reference launch outside the approved BASE count. Keep the `gpu-guard.json`, `invocation.json`, `native-observation.json`, `checkpoint.json`, and raw metrics from every attempt. The launch guard checks device identity, the frozen per-device free-memory floor, absence of compute processes, and zero utilization.

The collector records the raw backward scalar for each completed update. The task declares strict absolute difference `< 0.01` for `total_loss`. Prepare records that rule and checks each BASE attempt independently. It does not compare TARGET, prove equivalence, or issue a formal acceptance result. TARGET stays `pending_candidate`.
