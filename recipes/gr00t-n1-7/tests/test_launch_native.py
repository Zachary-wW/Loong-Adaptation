from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from task import runner
from tests.cli_fixture import write_stub_gpu_guard
from task.preflight import fingerprint
from task.schema import canonical


RECIPE = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(RECIPE), *sys.path]):
    import launch_native
    from dataset_view import dataset_view as real_dataset_view
    from native_capture import StepObservation


ENTRY = "gr00t/experiment/launch_finetune.py"
SHELL = "examples/finetune.sh"
EXPERIMENT = "gr00t.experiment.experiment"
PROCESSOR = "nvidia/Cosmos-Reason2-2B"


@dataclass
class Parsed:
    base_model_path: str
    dataset_path: str
    output_dir: str
    modality_config_path: str
    num_gpus: int = 1
    use_wandb: bool = False
    skip_weight_loading: bool = False
    max_steps: int = 31


@dataclass
class Training:
    start_from_checkpoint: str
    output_dir: str
    num_gpus: int = 1
    use_wandb: bool = False
    skip_weight_loading: bool = False
    max_steps: int = 31
    experiment_name: str | None = None
    dataloader_num_workers: int = 4
    transformers_cache_dir: str | None = None
    transformers_access_token: str | None = None


@dataclass
class Dataset:
    dataset_paths: list
    embodiment_tag: str = "fixture"


@dataclass
class Data:
    datasets: list
    modality_configs: dict


@dataclass
class Model:
    model_name: str = PROCESSOR


@dataclass
class Config:
    data: Data
    training: Training
    model: Model
    load_config_path: str | None = None

    def validate(self):
        pass


class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.upstream = self.root / "upstream"
        self.output = self.root / "attempt"
        self.output.mkdir()
        for name in ("stdout.log", "stderr.log", "invocation.json"):
            (self.output / name).write_text("runner\n")
        self.assets = {name: self.root / name
                       for name in ("dataset", "checkpoint", "tokenizer", "config")}
        for path in self.assets.values():
            path.mkdir()
        self.write(self.assets["dataset"] / "meta/tasks.jsonl", "original\n")
        self.write(self.assets["dataset"] / "data/payload", "dataset\n")
        self.write(self.assets["checkpoint"] / "config.json", {"model_name": PROCESSOR})
        self.write(self.assets["tokenizer"] / "tokenizer.json", {})
        self.modality_source = self.upstream / "examples/fixture_modality.py"
        self.write(self.modality_source, "# trusted fixture modality\n")
        self.modality = {
            "state": {"delta_indices": [0], "modality_keys": ["arm"]},
            "action": {"delta_indices": [0], "modality_keys": ["arm"]},
        }
        meta = self.assets["dataset"] / "meta"
        self.write(meta / "modality.json", {
            group: {"arm": {"start": 0, "end": 1}} for group in self.modality
        })
        features = {name: {"dtype": "float32", "shape": [1]}
                    for name in ("observation.state", "action")}
        self.write(meta / "info.json", {"features": features})
        self.write(meta / "stats.json", {
            name: {field: [0] for field in ("mean", "std", "min", "max", "q01", "q99")}
            for name in features
        })
        self.write(self.assets["config"] / "modality.json", self.modality)
        self.write(self.upstream / SHELL, "exit 99 # capture only, never run here\n")
        self.write(self.upstream / ENTRY, """import tyro
from gr00t.experiment.experiment import configure, run
run(configure(tyro.cli(None)))
""")
        self.experiment = ModuleType(EXPERIMENT)
        self.experiment.__file__ = str(self.upstream / "gr00t/experiment/experiment.py")
        self.write(Path(self.experiment.__file__), "# offline experiment replacement\n")
        self.experiment.configure = self.configure
        self.experiment.run = self.run_experiment
        self.experiment.TrainingArguments = lambda: self.args
        self.tyro = ModuleType("tyro")
        self.tyro.cli = self.parse
        self.cli = {
            "base_model_path": str(self.assets["checkpoint"]),
            "dataset_path": str(self.assets["dataset"]),
            "output_dir": str(self.root / "unused-original-output"),
            "modality_config_path": str(self.modality_source),
            "num_gpus": 1, "use_wandb": False, "skip_weight_loading": False, "max_steps": 31,
        }
        self.argv = [ENTRY]
        for key in ("base_model_path", "dataset_path", "output_dir", "modality_config_path", "max_steps"):
            self.argv.extend(["--" + key, str(self.cli[key])])
        self.write(self.assets["config"] / "config.json", {
            "embodiment_tag": "fixture",
            "data": {"datasets": [{"dataset_paths": [str(self.assets["dataset"])],
                                   "embodiment_tag": "fixture"}]},
            "training": vars(Training(str(self.assets["checkpoint"]), self.cli["output_dir"])),
            "model": {"model_name": PROCESSOR},
        })
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        self.entry_sha = sha(self.upstream / ENTRY)
        self.shell_sha = sha(self.upstream / SHELL)
        self.provenance = {
            "upstream_root": str(self.upstream), "argv": self.argv, "native_cli_values": self.cli,
            "source_sha256": {str(path): sha(path) for path in
                              (self.upstream / ENTRY, self.upstream / SHELL, self.modality_source)},
        }
        self.args = SimpleNamespace(
            process_index=0, world_size=1, gradient_accumulation_steps=1, seed=41,
            per_device_train_batch_size=1, train_batch_size=1, fp16=False, bf16=True,
            optim="adamw_torch", optim_args=None, deepspeed=None, fsdp=[],
            learning_rate=0.01, weight_decay=0.1, adam_beta1=0.9, adam_beta2=0.999,
            adam_epsilon=1e-8, max_grad_norm=1.0, max_steps=31,
            lr_scheduler_type="cosine", lr_scheduler_kwargs={}, warmup_ratio=0.1,
            get_warmup_steps=lambda steps: 4, report_to=[], device=SimpleNamespace(type="cuda"), n_gpu=1,
        )
        self.contract = {
            "base_paths": [{"path": str(self.upstream)}, {"path": str(RECIPE)}],
            "base_launch": {"entrypoint": str(RECIPE / "launch_native.py"), "artifacts": []},
            "metrics": {"total_loss": {"required": True}},
            "budget": {"gpus": 1},
            "training": {
                "seed": 41, "precision": "bf16", "world_size": 1, "micro_batch_size": 1,
                "step_unit": "global_optimizer_step", "start_step": 0, "steps": 2,
                "gradient_accumulation_steps": 1,
                "optimizer": {"name": "adamw_torch", "config": {
                    "learning_rate": 0.01, "weight_decay": 0.1, "betas": [0.9, 0.999],
                    "eps": 1e-8, "max_grad_norm": 1.0,
                }},
                "scheduler": {"name": "cosine", "config": {
                    "max_steps": 31, "warmup_ratio": 0.1, "warmup_steps": 4, "num_cycles": 0.5,
                }},
                "sample_ids_by_rank": {"0": ["episode:7:frame:0", "episode:7:frame:1"]},
            },
        }
        self.records = (StepObservation(0, ("episode:7:frame:0",), 0.5, 0.5),
                        StepObservation(1, ("episode:7:frame:1",), 0.25, 0.25))
        self.events = []
        self.contract_path = self.root / "task.yaml"

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(canonical(value) if isinstance(value, dict) else value.encode())

    def parse(self, _cls):
        values = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
        return Parsed(*(values["--" + key] for key in
                        ("base_model_path", "dataset_path", "output_dir", "modality_config_path")),
                      max_steps=int(values["--max_steps"]))

    def configure(self, parsed):
        module = ModuleType(self.modality_source.stem)
        module.__file__ = parsed.modality_config_path
        sys.modules[module.__name__] = module
        return Config(Data([Dataset([parsed.dataset_path])], {"fixture": self.modality}),
                      Training(parsed.base_model_path, parsed.output_dir, max_steps=parsed.max_steps),
                      Model())

    @contextmanager
    def view(self, dataset, *, modality_config, runtime_dir, derived_stats):
        self.assertEqual(dataset, self.assets["dataset"])
        self.assertEqual(modality_config, self.assets["config"] / "modality.json")
        self.assertIsNone(derived_stats)
        self.events.append("view")
        with real_dataset_view(dataset, modality_config=modality_config,
                               runtime_dir=runtime_dir, derived_stats=derived_stats) as private:
            yield private
        self.assertFalse((self.output / "effective.json").exists())
        self.events.append("view checked")

    @contextmanager
    def window(self, experiment, plan):
        self.assertIs(experiment, self.experiment)
        self.assertEqual(plan.batches, tuple(record.sample_ids for record in self.records))
        self.assertEqual(plan.num_workers, 4)
        self.events.append("window")
        yield SimpleNamespace(records=self.records, training_args=self.args)
        self.events.append("window checked")

    def run_experiment(self, config):
        self.assertTrue((Path.cwd() / PROCESSOR).samefile(self.assets["tokenizer"]))
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(Path(config.training.output_dir).parent, self.output)
        self.assertEqual(config.training.start_from_checkpoint, str(self.assets["checkpoint"]))
        self.assertEqual(config.training.max_steps, 31)
        dataset = Path(config.data.datasets[0].dataset_paths[0])
        copied = dataset / "meta/tasks.jsonl"
        self.assertFalse(copied.samefile(self.assets["dataset"] / "meta/tasks.jsonl"))
        self.assertTrue((dataset / "data/payload").samefile(self.assets["dataset"] / "data/payload"))
        copied.write_text("private rewrite\n")
        self.args.output_dir = config.training.output_dir
        self.experiment.TrainingArguments()
        self.events.append("native run")

    def bind_contract(self):
        self.write(self.assets["config"] / "provenance.json", self.provenance)
        self.contract["assets"] = {
            name: {"path": str(path), "sha256": fingerprint(path)}
            for name, path in self.assets.items()
        }
        self.contract_path.write_bytes(canonical(self.contract))

    def invoke(self, argv, env):
        with patch.dict(sys.modules, {EXPERIMENT: self.experiment, "tyro": self.tyro}), \
             patch.dict(os.environ, env), \
             patch.multiple(launch_native, SHELL_SHA256=self.shell_sha, ENTRY_SHA256=self.entry_sha,
                            dataset_view=self.view, observe_native_window=self.window), \
             patch.object(sys, "argv", argv):
            launch_native.main()

    def launch(self, *, before=None):
        self.bind_contract()
        if before:
            before()
        self.invoke(["launch_native.py", "--output-dir", str(self.output)],
                    {"MODELADAPTER_CONTRACT": str(self.contract_path)})

    def test_runner_entry_executes_only_checked_native_flow_and_publishes_after_exit(self):
        self.launch()
        self.assertEqual(self.events, ["view", "window", "native run", "window checked", "view checked"])
        rows = (json.loads(line) for line in (self.output / "metrics.jsonl").read_text().splitlines())
        self.assertEqual([row["metrics"]["total_loss"] for row in rows], [0.5, 0.25])
        self.assertEqual((self.assets["dataset"] / "meta/tasks.jsonl").read_text(), "original\n")

    def test_gpu_contract_rejects_cpu_trainer_before_use(self):
        self.contract["budget"]["gpus"] = 1
        self.args.device = SimpleNamespace(type="cpu")
        self.args.n_gpu = 0
        with self.assertRaisesRegex(ValueError, "CUDA.*n_gpu=1"):
            self.launch()
        self.assertNotIn("native run", self.events)
        self.assertFalse((self.output / "effective.json").exists())

    def test_gpu_contract_rejects_device_count_and_type_mismatches(self):
        self.contract["budget"]["gpus"] = 1
        for index, (kind, count) in enumerate((("cuda", 0), ("cuda", 2), ("cpu", 1), ("mps", 1))):
            with self.subTest(device=kind, n_gpu=count):
                self.output = self.root / f"device-{index}"
                self.output.mkdir()
                self.events.clear()
                self.args.device = SimpleNamespace(type=kind)
                self.args.n_gpu = count
                with self.assertRaisesRegex(ValueError, "CUDA.*n_gpu=1"):
                    self.launch()
                self.assertNotIn("native run", self.events)
                self.assertFalse((self.output / "effective.json").exists())

    def test_gpu_contract_rejects_multiple_reserved_devices(self):
        self.contract["budget"]["gpus"] = 2
        self.args.device = SimpleNamespace(type="cuda")
        self.args.n_gpu = 2
        with self.assertRaisesRegex(ValueError, "single GPU"):
            self.launch()
        self.assertEqual(self.events, [])
        self.assertFalse((self.output / "effective.json").exists())

    def test_gpu_contract_accepts_one_cuda_device(self):
        self.contract["budget"]["gpus"] = 1
        self.args.device = SimpleNamespace(type="cuda")
        self.args.n_gpu = 1
        self.launch()
        self.assertIn("native run", self.events)
        self.assertTrue((self.output / "effective.json").is_file())

    def test_rejects_legacy_processor_binding_alongside_tokenizer(self):
        self.assets["processor"] = self.assets["tokenizer"]
        with self.assertRaisesRegex(ValueError, "unexpected BASE asset names"):
            self.launch()
        self.assertEqual(self.events, [])

    def test_rejects_argv_overrides_before_dispatch(self):
        for flag in ("--max-steps", "--no-use-wandb", "--base-model-path"):
            with self.subTest(flag=flag):
                self.argv.extend((flag, "313"))
                if flag == "--no-use-wandb":
                    self.argv.extend(("--use_wandb", "false"))
                try:
                    with self.assertRaisesRegex(ValueError, "duplicate native option"):
                        self.launch()
                finally:
                    del self.argv[-(4 if flag == "--no-use-wandb" else 2):]
        self.assertEqual(self.events, [])

    def test_rejects_a_checkpoint_outside_the_frozen_binding(self):
        self.cli["base_model_path"] = str(self.assets["tokenizer"])
        self.argv[self.argv.index("--base_model_path") + 1] = self.cli["base_model_path"]
        with self.assertRaisesRegex(ValueError, "does not match the bound checkpoint"):
            self.launch()
        self.assertEqual(self.events, [])

    def test_rejects_mutated_asset_or_unreviewed_script(self):
        payload = self.assets["dataset"] / "data/payload"
        with self.assertRaisesRegex(ValueError, "asset digest changed: dataset"):
            self.launch(before=lambda: payload.write_text("mutated"))
        with self.assertRaisesRegex(ValueError, "unsupported upstream entrypoint"):
            self.launch(before=lambda: (self.upstream / SHELL).write_text("unreviewed"))
        self.assertEqual(self.events, [])

    def test_rejects_contract_drift_before_trainer_is_called(self):
        cases = (
            ("seed", 29, "native training.seed"),
            ("bf16", False, "native training.precision"),
            ("per_device_train_batch_size", 2, "native training.micro_batch_size"),
            ("gradient_accumulation_steps", 2, "native training.gradient_accumulation_steps"),
            ("max_steps", 32, "native training.scheduler"),
            ("warmup_ratio", 0.3, "native training.scheduler"),
            ("optim", "adamw_torch_fused", "unsupported optimizer profile"),
        )
        for index, (key, value, message) in enumerate(cases):
            with self.subTest(field=key):
                self.output = self.root / f"drift-{index}"
                self.output.mkdir()
                with patch.object(self.args, key, value):
                    with self.assertRaisesRegex(ValueError, message):
                        self.launch()
                self.assertNotIn("native run", self.events)
                self.assertFalse((self.output / "effective.json").exists())

    def test_view_failure_after_training_prevents_evidence_publication(self):
        view = self.view

        @contextmanager
        def rejected_view(*args, **kwargs):
            with view(*args, **kwargs) as path:
                yield path
            raise ValueError("post-run dataset check failed")

        self.view = rejected_view
        with self.assertRaisesRegex(ValueError, "post-run dataset check failed"):
            self.launch()
        self.assertIn("native run", self.events)
        self.assertFalse((self.output / "effective.json").exists())
        self.assertFalse((self.output / "metrics.jsonl").exists())

    def test_requires_checked_trainer_arguments_even_if_observer_returns_records(self):
        self.experiment.run = lambda config: None
        with self.assertRaisesRegex(ValueError, "checked native TrainingArguments"):
            self.launch()
        self.assertFalse((self.output / "effective.json").exists())

    def test_run_base_can_dispatch_entry_and_collect_with_an_offline_process_double(self):
        self.contract.update(schema_version="2", evidence_kind="official_base",
                             comparison={"base_repetitions": 1}, base_env={"python": sys.executable})
        self.contract["budget"].update(max_wall_seconds=30, max_gpu_hours=1, min_free_memory_mib=4096)
        self.contract["gpu_inventory"] = {"visible_devices": ["0"], "selected_uuids": ["GPU-unit"]}

        self.contract["base_launch"].update(
            args=["--output-dir", "{output_dir}"], cwd=str(RECIPE),
            env={"CUDA_VISIBLE_DEVICES": "0"}, timeout_seconds=20,
        )
        self.bind_contract()

        def process(argv, *, cwd, env, **kwargs):
            self.assertEqual(argv[:3], [sys.executable, "-B", str(RECIPE / "launch_native.py")])
            self.assertEqual(cwd, str(RECIPE))
            self.assertEqual(env["MODELADAPTER_CONTRACT"], str(self.contract_path))
            self.assertTrue(kwargs["start_new_session"])
            self.output = Path(argv[-1])
            self.invoke(argv[2:], env)
            return SimpleNamespace(pid=1, returncode=0, wait=lambda timeout: 0)

        with patch.object(runner, "check_identities") as identity, \
             patch.object(runner.subprocess, "Popen", side_effect=process), \
             patch.object(runner, "check_gpu_launch", side_effect=write_stub_gpu_guard), \
             patch.object(runner.os, "killpg", side_effect=ProcessLookupError):
            summary = runner.run_base(self.contract, self.root / "baseline", self.contract_path)
        self.assertEqual(summary["base_invocations"], 1)
        self.assertEqual(identity.call_count, 2)
        self.assertEqual(self.events, ["view", "window", "native run", "window checked", "view checked"])
