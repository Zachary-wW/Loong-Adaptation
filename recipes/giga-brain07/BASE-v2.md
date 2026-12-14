# Prepare the GigaBrain 0.7 V2 BASE task

Use this procedure in a prepared Docker or training environment to bind the original A2D training recipe to a new V2 task. Verify the source archive SHA-256 before unpacking it. Run from the source root and mount source and assets read-only. The [recipe runbook](README.md) contains shared setup, the historical V1 example and current TARGET capture requirements.

## Get the owner inputs

1. Create a fresh run directory outside the source, environment, asset, and TARGET roots. Save the strict ten-key `v31-task.yaml` in the run directory. Use the paths and format in the [container setup](README.md#在容器内准备运行). Keep `scope: all` in the owner input. The generated task uses `scope: train`.
2. Obtain the owner-approved V2 native config JSON. Do not edit the mounted V1 config. Use the native A2D recipe with ordinal `0`, one rank, FP32, seed `6666`, per-rank batch size `1`, gradient accumulation `1`, and no loader workers or resume. Set `train.max_steps` to the approved number of optimizer updates. Keep the dataset, checkpoint, tokenizers, norm stats, AdamW, and WarmupCosineScheduler settings from the bound recipe. Confirm that checkpoint settings produce a checkpoint inside the attempt directory for the proposed window.
3. Set `run`, `approved_config`, `steps`, `base_repetitions`, and `target_repetitions` in the container shell. Set `base_python` and `artifacts` as in the container setup. Supply all three counts explicitly. The binder does not choose a training window or a repetition count. The existing limits remain one GPU, 3,600 seconds per BASE attempt, at most two BASE runs, two allocated GPU-hours, and 7,200 wall seconds. The two-run limit applies to BASE only. The owner must still approve the actual counts, GPU window, and budget before launch.

## Check the CPU path and bind the task

Run the CPU fixture suite in the container. This command does not request a GPU or run official training:

```sh
set -eu
for test_file in test_giga07_sample_plan.py test_native_giga07.py test_stage_binding.py test_target_collector.py; do
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
    "$base_python" -B -m unittest discover -s recipes/giga-brain07/tests -p "$test_file" -q
done
```

The shared Task, Judge and Workflow checks are outside this recipe loop. Run `./scripts/test.sh` from the repository root for the full CPU suite.

Run the CPU planner and binder with the approved inputs. The planner builds the native loader and reads the first `steps` delivered batches. It does not build a model, call training, or use CUDA. The binder checks the plan against the config and input fingerprints. It copies the plan and approved config bytes into the content-addressed probe stage. The native config loads the staged FAST and norm stats. The original approved config is bound separately as provenance.

```sh
CUDA_VISIBLE_DEVICES= PYTHONPATH= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  "$base_python" -B recipes/giga-brain07/collect_sample_plan.py \
    --schema-version 2 --task "$run/v31-task.yaml" --config "$approved_config" \
    --steps "$steps" --output "$run/sample-plan.json"

PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  "$base_python" -B recipes/giga-brain07/stage_binding.py \
    --schema-version 2 --task "$run/v31-task.yaml" --config "$approved_config" \
    --steps "$steps" --base-repetitions "$base_repetitions" \
    --target-repetitions "$target_repetitions" --sample-plan "$run/sample-plan.json" \
    --docker-root "$run/docker-stage" --output "$run/task.yaml"
```

Expect `SAMPLE_PLAN_WRITTEN` and `BOUND_TASK_WRITTEN`. If the CUDA toolkit lives outside `/usr/local/cuda`, pass `--cuda-include` to the binder. The binder checks toolkit files but does not start CUDA. On an error, stop and keep the logs. Do not substitute fixture IDs or reuse a partial stage.

## Stop for GPU authorization

CPU checks do not establish the official BASE result. Before the first GPU run, inspect the container's native sources and config. Check rank-0 sampler setup, native `cur_step - 1` at backward, the scalar passed to backward as `total_loss`, the post-call optimizer skip flag, scheduler progress and zero-grad order, and the attempt-local checkpoint policy. On the authorized run, confirm that FSDP2 delivers the same first-window IDs as the CPU planner. The CPU doubles test these assumptions but cannot confirm the installed upstream behavior.

Run the [preflight check](README.md#检查已绑定的任务). After approval, use [Task prepare](../../task/README.md) with the same bound task and fresh freeze destination. Do not add a separate reference launch outside the approved BASE count. Keep the `gpu-guard.json`, `invocation.json`, `native-observation.json`, `checkpoint.json`, and raw metrics from every attempt. The usual guard requires ordinal `0`, at least 81,920 MiB free, no compute processes, and zero utilization.

V2 records the raw backward scalar for each completed update. The task declares strict absolute difference `< 0.01` for `total_loss`. Prepare records that rule and checks each BASE attempt independently. It does not compare TARGET, prove equivalence, or issue a formal acceptance result. TARGET stays `pending_candidate`.
