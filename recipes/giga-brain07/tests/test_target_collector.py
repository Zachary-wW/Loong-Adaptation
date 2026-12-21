"""Unit tests for the formal GigaBrain 0.7 TARGET collector.

These tests cover the contract-to-native mapping and the raw trainer-metrics
conversion without importing torch or launching the 3.5B model.
"""

from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock
from zipimport import zipimporter

MODULE_PATH = Path(__file__).resolve().parents[1] / "target_collector.py"
A2D_EXAMPLE = Path("examples/giga_brain07/finetuning/run_giga_brain07_a2d_finetune.sh")

_ORIGINAL_ENV = dict(os.environ)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(MODULE_PATH.parent))
try:
    import native_roots
    import split_target  # Imported by the collector's single-rank data check.
    import target_capture
finally:
    sys.path.pop(0)

collector = _load_module("giga07_target_collector", MODULE_PATH)
os.environ.clear()
os.environ.update(_ORIGINAL_ENV)


def _asset(root: Path, name: str) -> dict[str, str]:
    path = root / name
    path.write_text('{"train": {}}' if name == "approved_config" else "fixture\n", encoding="utf-8")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "version": "fixture",
    }


def _contract(root: Path, *, steps: int = 3, world_size: int = 1) -> dict:
    assets = {
        name: _asset(root, name)
        for name in (
            "approved_config",
            "checkpoint",
            "config",
            "dataset",
            "fast_tokenizer",
            "norm_stats",
            "probe",
            "tokenizer",
        )
    }
    samples = {
        str(rank): [
            f"episode:{rank}:frame:{step}"
            for step in range(steps)
        ]
        for rank in range(world_size)
    }
    return {
        "schema_version": "2",
        "evidence_kind": "official_base",
        "assets": assets,
        "base_launch": {"env": {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}},
        "training": {
            "seed": 6666,
            "precision": "fp32",
            "micro_batch_size": 1,
            "world_size": world_size,
            "gradient_accumulation_steps": 1,
            "optimizer": {
                "name": "AdamW",
                "config": {
                    "betas": [0.9, 0.95],
                    "eps": 1e-08,
                    "lr": 2.5e-05,
                    "weight_decay": 1e-10,
                },
            },
            "scheduler": {
                "name": "WarmupCosineScheduler",
                "config": {
                    "decay_steps": 300,
                    "end_value": 0.1,
                    "warmup_steps": 10,
                },
            },
            "step_unit": "global_optimizer_step",
            "start_step": 0,
            "steps": steps,
            "sample_ids_by_rank": samples,
        },
    }


def _flag_value(args: list[str], flag: str) -> str:
    index = args.index(flag)
    return args[index + 1]


class TargetCollectorMappingTest(unittest.TestCase):
    def setUp(self) -> None:
        allocation = mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4"})
        allocation.start()
        self.addCleanup(allocation.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.contract = _contract(self.root)
        self.output = self.root / "output"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _make_a2d_split_snapshot(self, *, native_a2d=True):
        for relative in (
            "loongforge/models/embodied/registry.py",
            "loongforge/data/embodied/giga_brain07/dataset.py",
            "loongforge/train.py",
        ):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        example = self.root / A2D_EXAMPLE
        example.parent.mkdir(parents=True)
        example.write_text("exit 91\n")
        if native_a2d:
            (self.root / collector.NATIVE_A2D_CAPABILITY).touch()

    def test_split_numerics_skips_candidate_shell_at_one_and_multiple_ranks(self):
        self._make_a2d_split_snapshot()
        packager = _load_module("giga07_a2d_packager", MODULE_PATH.with_name("package_target_collector.py"))
        mounted = self.root / "collector.py"
        packager.package(mounted)

        for world_size in (1, 2):
            with self.subTest(world_size=world_size):
                contract = _contract(self.root, steps=30, world_size=world_size)
                assets = {name: entry["path"] for name, entry in contract["assets"].items()}
                Path(assets["approved_config"]).write_text(json.dumps({"train": {
                    "activation_checkpointing": True,
                    "activation_class_names": ["Gemma2DecoderLayerWithExpert__##__26"],
                }}))
                devices = ["3", "5"][:world_size]
                if world_size == 2:
                    with self.assertRaisesRegex(collector.CollectorError, "supports exactly one rank"):
                        collector._numerics(contract, self.root, self.output / "rejected")
                    self.assertFalse((self.output / "rejected").exists())
                    (self.root / collector.NATIVE_A2D_CAPABILITY).unlink()
                with (
                    mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ",".join(devices)}),
                    mock.patch.object(collector, "__loader__", zipimporter(str(mounted))),
                    mock.patch.object(collector.subprocess, "run") as preview,
                    mock.patch.object(collector.subprocess, "Popen") as launch,
                    mock.patch.object(collector, "_run_command", return_value=0) as execute,
                    mock.patch.object(collector, "_publish_observations", return_value=(30 * world_size,) * 2) as publish,
                ):
                    collector._numerics(contract, self.root, self.output / str(world_size))
                preview.assert_not_called()
                launch.assert_not_called()
                publish.assert_called_once()
                execute.assert_called_once()
                cmd, env, cwd, *_ = execute.call_args.args
                self.assertTrue(cwd.is_dir())
                self.assertEqual(cmd[:6], [
                    sys.executable, "-I", "-B", "-m", "torch.distributed.run", "--rdzv-backend",
                ])
                self.assertEqual(_flag_value(cmd, "--nproc-per-node"), str(world_size))
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], ",".join(devices))
                self.assertEqual(env["OPENBLAS_NUM_THREADS"], "2")
                self.assertEqual(env["NUMEXPR_NUM_THREADS"], "2")
                self.assertNotIn(str(self.root / A2D_EXAMPLE), cmd)
                self.assertEqual(_flag_value(cmd, "--train-iters"), "30")
                self.assertEqual(_flag_value(cmd, "--lr-decay-iters"), "300")
                entry = str(self.root.resolve() / "loongforge/train.py")
                rank_args = cmd[cmd.index("--split-worker") + 1:]
                patterns = _flag_value(cmd, "--activation-checkpoint-module-patterns").split(",")
                if world_size == 1:
                    self.assertEqual(rank_args[:3], ["--fresh-checkpoint", assets["checkpoint"], entry])
                    self.assertEqual(_flag_value(cmd, "--pretrained-checkpoint"), assets["checkpoint"])
                    self.assertEqual(_flag_value(cmd, "--dataset-path"), assets["dataset"])
                    self.assertIn("--no-fsdp-cast-forward-inputs", cmd)
                    self.assertEqual(patterns, [f"policy.paligemma_with_expert.layers.{i}" for i in range(26)])
                else:
                    self.assertEqual(rank_args[0], entry)
                    self.assertIn(f"data.data_path={assets['dataset']}", cmd)
                    self.assertIn(f"model.pretrained={assets['checkpoint']}", cmd)
                    self.assertEqual(patterns, [f"paligemma_with_expert.layers.{i}" for i in range(26)])

    def test_native_roots_are_explicit_and_match_frozen_base_bindings(self):
        pinned = []
        for name in ("shims", *native_roots.NATIVE_ROOT_NAMES):
            path = self.root.resolve() / name
            path.mkdir()
            (path / "source.py").write_text("# frozen input\n")
            pinned.append({"path": str(path), "sha256": target_capture._fingerprint(path)})
        self.contract["base_paths"] = pinned
        self.assertEqual(collector._native_import_paths(self.contract), [])
        native = native_roots.native_root_bindings(pinned)
        self.contract["assets"].update(native)
        self.assertEqual(set(collector._native_import_paths(self.contract)),
                         {binding["path"] for binding in pinned[1:]})
        key = "native-giga-models"
        self.contract["assets"][key]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "must match the bound BASE"):
            collector._native_import_paths(self.contract)
        self.contract["assets"][key]["sha256"] = pinned[1]["sha256"]
        (Path(native[key]["path"]) / "source.py").write_text("# changed input\n")
        with self.assertRaisesRegex(collector.CollectorError, "invalid native source binding"):
            collector._native_import_paths(self.contract)

    def test_current_example_matches_trusted_native_arguments_on_cpu(self):
        candidate = os.environ.get("M01_CURRENT_CANDIDATE")
        if not candidate or sys.platform != "darwin":
            self.skipTest("set M01_CURRENT_CANDIDATE to run the example in the macOS sandbox")
        snapshot = Path(candidate).resolve(strict=True)
        contract = _contract(self.root, steps=30)
        contract["training"]["micro_batch_size"] = 20
        assets = {name: entry["path"] for name, entry in contract["assets"].items()}
        Path(assets["approved_config"]).write_text(json.dumps({"train": {
            "activation_checkpointing": True,
            "activation_class_names": ["Gemma2DecoderLayerWithExpert__##__26"],
        }}))
        env = {
            "PATH": f"{Path(sys.executable).parent}:{os.defpath}",
            "CUDA_VISIBLE_DEVICES": "",
            "MASTER_ADDR": "127.0.0.1",
            "OUTPUT_DIR": str(self.output),
            "PRETRAINED_CHECKPOINT": assets["checkpoint"],
            "DATA_PATH": assets["dataset"],
            "TOKENIZER_PATH": assets["tokenizer"],
            "FAST_TOKENIZER_PATH": assets["fast_tokenizer"],
            "NORM_STATS_PATH": assets["norm_stats"],
            "VIDEO_BACKEND": "torchcodec",
        }
        plan = json.loads(subprocess.check_output([
            "/usr/bin/sandbox-exec", "-p",
            '(version 1) (allow default) (deny file-write*) (deny network*)',
            "/bin/bash", str(snapshot / A2D_EXAMPLE), "--print-argv",
            "data.enable_image_aug=false", "model.enable_next_token_prediction=true", "model.llm_loss_weight=0.0",
        ], env=env, text=True, timeout=15))
        entry = str(snapshot / "loongforge/train.py")
        self.assertTrue(collector._uses_native_a2d(contract, snapshot))
        self.assertEqual(plan["argv"][plan["argv"].index(entry) + 1:], collector._native_arguments(
            contract, self.output, split_layout=True, steps=30, native_a2d=True,
        ))

    def test_split_layout_uses_native_engine_and_frozen_window(self):
        registry = self.root / "loongforge/models/embodied/registry.py"
        registry.parent.mkdir(parents=True)
        registry.touch()
        with self.assertRaisesRegex(collector.CollectorError, "entry"):
            collector._training_command(self.contract, self.root, self.output, ["3"])
        self._make_a2d_split_snapshot(native_a2d=False)
        self.assertFalse(collector._uses_native_a2d(self.contract, self.root))
        with self.assertRaisesRegex(collector.CollectorError, "requires a collector built"):
            collector._training_command(self.contract, self.root, self.output, ["3"])

        packager = _load_module("giga07_packager", MODULE_PATH.with_name("package_target_collector.py"))
        mounted = self.root / "collector.py"
        packager.package(mounted)
        with mock.patch.object(collector, "__loader__", zipimporter(str(mounted))):
            cmd = collector._training_command(self.contract, self.root, self.output, ["3"])
        self.assertEqual(_flag_value(cmd, "--nproc-per-node"), "1")
        self.assertEqual(_flag_value(cmd, "--master-addr"), "127.0.0.1")
        worker = cmd.index("--no-python") + 1
        self.assertEqual(cmd[worker:worker + 6], [
            sys.executable, "-I", "-B", str(mounted.resolve()), "--split-worker",
            str(self.root.resolve() / "loongforge/train.py"),
        ])
        self.assertEqual(_flag_value(cmd, "--train-iters"), "3")
        self.assertEqual(_flag_value(cmd, "--training-phase"), "sft")
        self.assertNotIn("--trainer-type", cmd)
        self.assertNotIn("--pretrained-checkpoint", cmd)
        self.assertIn(f"data.data_path={self.contract['assets']['dataset']['path']}", cmd)
        self.assertIn(f"model.pretrained={self.contract['assets']['checkpoint']['path']}", cmd)
        self.assertIn("data.enable_image_aug=false", cmd)
        name = "loongforge.models.embodied.giga_brain07.modeling_giga_brain07"
        module = ModuleType(name)
        policy_file = registry.parent / "giga_brain07/modeling_giga_brain07.py"
        policy_file.parent.mkdir()
        policy_file.touch()
        module.__file__ = str(policy_file)
        module_base = type("Module", (), {})
        module.GigaBrain07Policy = type("GigaBrain07Policy", (module_base,), {"__module__": name})
        adapter = type("GigaBrain07Registered", (module_base,), {"__module__": name})
        trainer = type("FinetuneTrainer", (), {})()
        trainer.training_args = SimpleNamespace(num_workers=0, seed=6666, per_device_batch_size=1, set_seed_by_rank=False)
        trainer.model_cfg = type("GigaBrain07ModelConfig", (), {})()
        trainer.data_cfg = GigaBrain07DataConfig()
        trainer.ctx = None
        trainer.dataloaders = {}
        model = adapter()
        model.policy = module.GigaBrain07Policy()
        trainer._build_model = mock.Mock(return_value=model)
        trainer._build_dataloaders = mock.Mock(return_value={"vla": SimpleNamespace(
            dataset=type("LeRobotV3Dataset", (), {})(),
        )})
        modules = {
            "torch": SimpleNamespace(nn=SimpleNamespace(Module=module_base)),
            "MODEL_REGISTRY": {"giga_brain07": adapter},
            "auto_import": mock.Mock(), "set_seed": mock.Mock(),
            "DistributedContext": mock.Mock(),
            "get_model_spec": mock.Mock(return_value=SimpleNamespace(engine="torch")),
            "build_model_trainer": mock.Mock(return_value=trainer),
        }
        argv = sys.argv
        with mock.patch.object(collector, "_bootstrap", return_value=modules) as bootstrap, mock.patch.dict(
            sys.modules, {name: module}
        ):
            collector._functional(self.contract, self.root, self.output)
        self.assertEqual(bootstrap.call_args.args[1], {
            "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
        })
        trainer._build_model.assert_called_once_with()
        self.assertIs(sys.argv, argv)
        modules["build_model_trainer"].assert_called_once_with("torch")
        trainer._build_dataloaders.assert_called_once_with()
        self.assertIs(trainer.ctx, modules["DistributedContext"].return_value)
        result = json.loads((self.output / "functional.json").read_text())
        self.assertEqual(result["registry"], "GigaBrain07Registered")
        self.assertEqual(result["model"], "GigaBrain07Policy")

    def test_candidate_split_functional_and_data_use_the_trainer_context_and_vla_loader(self):
        self._make_a2d_split_snapshot()
        registry = self.root / "loongforge/models/embodied/registry.py"
        name = "loongforge.models.embodied.giga_brain07.modeling_giga_brain07"
        module = ModuleType(name)
        policy_path = registry.parent / "giga_brain07/modeling_giga_brain07.py"
        policy_path.parent.mkdir()
        policy_path.touch()
        module.__file__ = str(policy_path)
        base = type("Module", (), {})
        module.GigaBrain07Policy = type("GigaBrain07Policy", (base,), {"__module__": name})
        torch = _FakeTorch()
        torch.nn = SimpleNamespace(Module=base)
        trainer = type("FinetuneTrainer", (), {})()
        trainer.ctx = None
        trainer.dataloaders = {}
        trainer.training_args = SimpleNamespace(num_workers=0, seed=6666, per_device_batch_size=1,
                                                set_seed_by_rank=False)
        trainer.model_cfg = type("GigaBrain07ModelConfig", (), {})()
        trainer.data_cfg = GigaBrain07DataConfig()
        ctx = SimpleNamespace(init=mock.Mock(), device="cpu")
        batches = [
            {"action": _FakeAction((1, 50, 32)), "debug_episode_index": [0], "debug_frame_index": [i]}
            for i in range(3)
        ]

        class Loader:
            dataset = type("LeRobotV3Dataset", (), {})()
            sampler = type("GigaBrain07Sampler", (), {})()

            def __iter__(self):
                return iter(batches)

        loader = Loader()

        def build_loader():
            self.assertIs(trainer.ctx, ctx)
            ctx.init.assert_called_once_with()
            return {"vla": loader}

        trainer._build_dataloaders = mock.Mock(side_effect=build_loader)
        trainer._build_model = mock.Mock(return_value=module.GigaBrain07Policy())
        modules = {
            "torch": torch, "MODEL_REGISTRY": {"giga_brain07": module.GigaBrain07Policy},
            "auto_import": mock.Mock(), "set_seed": mock.Mock(),
            "DistributedContext": mock.Mock(return_value=ctx),
            "get_model_spec": mock.Mock(return_value=SimpleNamespace(engine="torch")),
            "build_model_trainer": mock.Mock(return_value=trainer),
        }

        def build_trainer(engine):
            self.assertEqual(engine, "torch")
            self.assertEqual(_flag_value(sys.argv, "--pretrained-checkpoint"),
                             self.contract["assets"]["checkpoint"]["path"])
            self.assertEqual(_flag_value(sys.argv, "--dataset-path"), self.contract["assets"]["dataset"]["path"])
            return trainer

        modules["build_model_trainer"].side_effect = build_trainer
        with (
            ExitStack() as restore_cwd,
            mock.patch.object(collector.subprocess, "run") as preview,
            mock.patch.object(collector.subprocess, "Popen") as launch,
            mock.patch.object(collector, "_bootstrap", return_value=modules),
            mock.patch.dict(sys.modules, {name: module}),
        ):
            restore_cwd.callback(os.chdir, Path.cwd())
            os.chdir(self.root)
            context = collector._functional(self.contract, Path("."), self.output)
            self.assertIs(context.loader, loader)
            self.assertEqual(context.device, "cpu")
            collector._data(self.contract, self.root, self.output)
            batches[0]["debug_frame_index"] = [99]
            with self.assertRaisesRegex(collector.CollectorError, "samples do not match"):
                collector._data(self.contract, self.root, self.output / "drift")

        preview.assert_not_called()
        launch.assert_not_called()
        self.assertTrue((self.output / "functional.json").is_file())
        self.assertEqual(json.loads((self.output / "samples.json").read_text()),
                         self.contract["training"]["sample_ids_by_rank"])
        self.assertFalse((self.output / "drift" / "samples.json").exists())
        trainer._build_dataloaders.assert_called_once_with()
        modules["set_seed"].assert_called_once_with(6666, False)
        trainer._build_model.assert_called_once_with()

    def test_split_functional_accepts_actual_adapter_and_bound_lazy_native_policy(self):
        name = "loongforge.models.embodied.giga_brain07.modeling_giga_brain07"
        adapter_module = ModuleType(name)
        adapter_path = self.root / "loongforge/models/embodied/giga_brain07/modeling_giga_brain07.py"
        adapter_path.parent.mkdir(parents=True)
        adapter_path.touch()
        adapter_module.__file__ = str(adapter_path)
        native_name = "giga_models.models.vla.giga_brain_0.modeling_giga_brain_0"
        native_module = ModuleType(native_name)
        native_root = self.root / "native-model-source"
        native_path = native_root / Path(*native_name.split(".")).with_suffix(".py")
        native_path.parent.mkdir(parents=True)
        native_path.write_text("# bound native policy\n")
        native_module.__file__ = str(native_path)
        module_base = type("Module", (), {})
        policy = type("GigaBrain07Policy", (module_base,), {"__module__": native_name})
        native_module.GigaBrain07Policy = policy
        adapter_module._import_native_policy = lambda: policy
        adapter = type("GigaBrain07Model", (module_base,), {"__module__": name})
        model = adapter()
        model.policy = policy()
        context = SimpleNamespace(
            registry=adapter,
            torch=SimpleNamespace(nn=SimpleNamespace(Module=module_base)),
            model_cfg=type("GigaBrain07ModelConfig", (), {})(),
            loader=SimpleNamespace(dataset=type("LeRobotV3Dataset", (), {})()),
            trainer=type("FinetuneTrainer", (), {})(),
            split_layout=True,
        )
        context.trainer._build_model = mock.Mock(return_value=model)
        self.contract["base_paths"] = [{
            "path": str(native_root), "sha256": target_capture._fingerprint(native_root),
        }]
        with mock.patch.object(collector, "_native_context", return_value=context), mock.patch.dict(
            sys.modules, {name: adapter_module, native_name: native_module, "target_capture": target_capture},
        ):
            collector._functional(self.contract, self.root, self.output)
            observed = json.loads((self.output / "functional.json").read_text())
            self.assertEqual(observed["registry"], "GigaBrain07Model")
            self.assertEqual(observed["model"], "GigaBrain07Policy")
            context.trainer._build_model.assert_called_once_with()
            model.policy = module_base()
            with self.assertRaisesRegex(collector.CollectorError, "built a different policy"):
                collector._functional(self.contract, self.root, self.output / "bad-model")
            self.assertFalse((self.output / "bad-model" / "functional.json").exists())
            model.policy = policy()
            native_path.write_text("# changed native policy\n")
            with self.assertRaisesRegex(collector.CollectorError, "source fingerprint differs"):
                collector._functional(self.contract, self.root, self.output)
            self.contract["base_paths"] = []
            with self.assertRaisesRegex(collector.CollectorError, "outside the bound BASE paths"):
                collector._functional(self.contract, self.root, self.output)

    def test_contract_and_native_arguments(self) -> None:
        collector._validate_contract(self.contract)
        args = collector._native_arguments(self.contract, self.output)

        self.assertEqual(_flag_value(args, "--model-name"), "giga_brain07")
        self.assertEqual(
            _flag_value(args, "--dataset-strategy"), "giga_brain07"
        )
        self.assertEqual(_flag_value(args, "--per-device-batch-size"), "1")
        self.assertEqual(_flag_value(args, "--num-workers"), "0")
        self.assertEqual(_flag_value(args, "--seed"), "6666")
        self.assertEqual(_flag_value(args, "--dtype"), "float32")
        self.assertEqual(_flag_value(args, "--optimizer"), "AdamW")
        self.assertEqual(_flag_value(args, "--lr-base"), "2.5e-05")
        self.assertEqual(_flag_value(args, "--lr-decay-style"), "giga_warmup_cosine")
        self.assertEqual(_flag_value(args, "--lr-warmup-iters"), "10")
        self.assertEqual(_flag_value(args, "--lr-decay-iters"), "300")
        self.assertEqual(_flag_value(args, "--adam-beta1"), "0.9")
        self.assertEqual(_flag_value(args, "--adam-beta2"), "0.95")
        self.assertEqual(_flag_value(args, "--adam-eps"), "1e-08")
        self.assertEqual(_flag_value(args, "--weight-decay"), "1e-10")
        self.assertEqual(_flag_value(args, "--clip-grad"), "0")
        self.assertEqual(_flag_value(args, "--save-interval"), "0")
        self.assertEqual(_flag_value(args, "--log-interval"), "1")
        self.assertEqual(_flag_value(args, "--wandb-mode"), "disabled")
        self.assertAlmostEqual(
            float(_flag_value(args, "--min-lr")), 2.5e-06, places=15
        )

        assets = self.contract["assets"]
        self.assertIn(f"data.data_path={assets['dataset']['path']}", args)
        self.assertIn(f"data.norm_stats_path={assets['norm_stats']['path']}", args)
        self.assertIn(
            f"data.tokenizer_model_path={assets['tokenizer']['path']}", args
        )
        self.assertIn(
            f"data.fast_tokenizer_path={assets['fast_tokenizer']['path']}", args
        )
        self.assertIn(f"model.pretrained={assets['checkpoint']['path']}", args)

    def test_recompute_and_allocation_follow_contract(self):
        path = Path(self.contract["assets"]["approved_config"]["path"])
        path.write_text(json.dumps({"train": {"activation_checkpointing": True,
                         "activation_class_names": ["Gemma2DecoderLayerWithExpert__##__2"]}}))
        args = collector._native_arguments(
            self.contract, self.output, split_layout=True, lr_decay_style="warmup_cosine"
        )
        self.assertEqual(_flag_value(args, "--lr-decay-style"), "warmup_cosine")
        typed_args = collector._native_arguments(
            self.contract, self.output, split_layout=True, data_path_field="dataset_path",
            fresh_checkpoint_flag=True,
        )
        dataset = self.contract["assets"]["dataset"]["path"]
        checkpoint = self.contract["assets"]["checkpoint"]["path"]
        self.assertIn(f"data.dataset_path={dataset}", typed_args)
        self.assertIn(f"data.data_path={dataset}", args)
        self.assertEqual(_flag_value(typed_args, "--pretrained-checkpoint"), checkpoint)
        self.assertNotIn(f"model.pretrained={checkpoint}", typed_args)
        self.assertNotIn("--pretrained-checkpoint", args)
        self.assertNotIn("data.num_workers=0", typed_args)
        self.assertNotIn("data.batch_size_per_gpu=1", typed_args)
        self.assertEqual(_flag_value(args, "--activation-checkpoint-module-patterns"),
                         "paligemma_with_expert.layers.0,paligemma_with_expert.layers.1")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), mock.patch.object(
            collector, "GPU_ALLOCATION", ""
        ), self.assertRaises(collector.CollectorError):
            collector._gpu_devices(1)

    def test_cpu_bootstrap_sets_threads_before_building_native_components(self):
        torch = SimpleNamespace(set_num_threads=mock.Mock())
        loongforge = ModuleType("loongforge")
        loongforge.__file__ = str(self.root / "loongforge/__init__.py")
        with (
            mock.patch.dict(sys.modules, {"torch": torch, "loongforge": loongforge}),
            mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "7", "MKL_NUM_THREADS": "9"}),
            mock.patch.object(sys, "path", sys.path[:]),
            mock.patch.object(collector, "_split_layout", side_effect=RuntimeError("stop before native imports")),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop before native imports"):
                collector._bootstrap(self.root, collector._cpu_thread_environment(self.contract))
            self.assertEqual(
                tuple(os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")),
                ("2", "2"),
            )
            torch.set_num_threads.assert_called_once_with(2)

    def test_training_environment(self) -> None:
        env = collector._training_environment(
            self.contract, self.root, self.output
        )

        self.assertEqual(
            env["PATH"],
            "/usr/local/bin:/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/bin:/bin",
        )
        self.assertEqual(env["PYTHONPATH"], str(self.root.resolve()))
        self.assertEqual(
            env[collector.TARGET_OBSERVATION_ENV],
            str(self.output / "work" / collector.TARGET_OBSERVATION_DIRNAME),
        )
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4")
        self.assertEqual(
            tuple(env.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")),
            ("2", "2"),
        )
        self.assertEqual(env["TRAIN_ITERS"], "3")
        self.assertEqual(env["SAVE_INTERVAL"], "0")
        self.assertEqual(env["BATCH_SIZE"], "1")
        self.assertEqual(env["GRADIENT_ACCUMULATION_STEPS"], "1")
        self.assertEqual(env["NUM_WORKERS"], "0")
        self.assertEqual(env["SEED"], "6666")
        self.assertEqual(env["DISTRIBUTED_STRATEGY"], "fsdp")
        self.assertEqual(env["DTYPE"], "float32")
        self.assertEqual(env["LR_BASE"], "2.5e-05")
        self.assertEqual(env["LR_WARMUP_ITERS"], "10")
        self.assertEqual(env["LR_DECAY_ITERS"], "300")
        self.assertEqual(env["ADAM_BETA1"], "0.9")
        self.assertEqual(env["ADAM_BETA2"], "0.95")
        self.assertEqual(env["ADAM_EPS"], "1e-08")
        self.assertEqual(env["WEIGHT_DECAY"], "1e-10")
        self.assertEqual(env["OUTPUT_DIR"], str(self.output / "train"))
        self.assertEqual(
            env["TENSORBOARD_DIR"], str(self.output / "train" / "tensorboard")
        )
        self.assertAlmostEqual(float(env["MIN_LR"]), 2.5e-06, places=15)

        # Triton resolves ptxas via TRITON_PTXAS_PATH, not PATH, so the
        # training child must receive the explicit toolkit path.
        with mock.patch.object(
            collector, "_find_tool", side_effect=lambda binary, key: f"/cuda/bin/{binary}"
        ):
            triton_env = collector._training_environment(
                self.contract, self.root, self.output
            )
        self.assertEqual(triton_env["TRITON_PTXAS_PATH"], "/cuda/bin/ptxas")
        self.assertEqual(
            triton_env["TRITON_CUOBJDUMP_PATH"], "/cuda/bin/cuobjdump"
        )
        self.assertEqual(
            triton_env["TRITON_NVDISASM_PATH"], "/cuda/bin/nvdisasm"
        )

        for key, env_name in (
            ("checkpoint", "CHECKPOINT_PATH"),
            ("tokenizer", "TOKENIZER_PATH"),
            ("fast_tokenizer", "FAST_TOKENIZER_PATH"),
            ("dataset", "DATA_PATH"),
            ("norm_stats", "NORM_STATS_PATH"),
        ):
            self.assertEqual(env[env_name], self.contract["assets"][key]["path"])

    def test_numerics_exports_frozen_threads_to_legacy_launcher(self):
        script = self.root / "examples/embodied/giga_brain07/run_giga_brain07_a2d_finetune.sh"
        script.parent.mkdir(parents=True)
        script.write_text('printf "%s %s\\n" "$OMP_NUM_THREADS" "$MKL_NUM_THREADS"\n')
        with (
            mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "7", "MKL_NUM_THREADS": "9"}),
            mock.patch.object(collector, "_publish_observations", return_value=(3, 3)),
        ):
            collector._numerics(self.contract, self.root, self.output)
        self.assertEqual((self.output / "work/train.stdout.log").read_text(), "2 2\n")

    def test_training_environment_rejects_missing_or_mismatched_frozen_threads(self):
        for env in ({}, {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "3"}):
            with self.subTest(env=env), mock.patch.dict(self.contract["base_launch"]["env"], env, clear=True):
                with self.assertRaisesRegex(collector.CollectorError, "must bind matching positive"):
                    collector._training_environment(self.contract, self.root, self.output)

    def test_multi_rank_allocation_and_environment(self) -> None:
        contract = _contract(self.root, world_size=2)
        collector._validate_contract(contract)

        with mock.patch.dict(
            os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}, clear=False
        ):
            self.assertEqual(collector._gpu_devices(2), ["2", "3"])
            env = collector._training_environment(
                contract, self.root, self.output, ["2", "3"]
            )
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,3")

        with mock.patch.dict(
            os.environ, {"CUDA_VISIBLE_DEVICES": "2"}, clear=False
        ):
            with self.assertRaisesRegex(
                collector.CollectorError, "has 1 devices for world_size 2"
            ):
                collector._gpu_devices(2)


class _FakeAction:
    def __init__(self, shape):
        self.shape = shape


class _FakeFinite:
    def all(self):
        return True


class _FakeTorch:
    @staticmethod
    def stack(items):
        return _FakeAction((len(items), 50, 32))

    @staticmethod
    def isfinite(value):
        return _FakeFinite()


class _FakeDataset:
    def __init__(self, identities):
        self.identities = identities

    def __len__(self):
        return len(self.identities)

    def __getitem__(self, index):
        episode, frame = self.identities[index]
        return {
            "action": _FakeAction((50, 32)),
            "debug_episode_index": episode,
            "debug_frame_index": frame,
        }


class GigaBrain07Sampler:
    ranks = []
    wrong_rank_one = False

    def __init__(self, size, *, batch_size, num_replicas, rank, shuffle, seed, drop_last):
        self.rank = rank
        self.ranks.append(rank)

    def __iter__(self):
        if self.rank == 0:
            return iter([0, 1, 2])
        if self.wrong_rank_one:
            return iter([6, 7, 8])
        return iter([3, 4, 5])


class GigaBrain07DataConfig:
    pass


class TargetCollectorDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.identities = [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 1),
            (1, 2),
            (9, 0),
            (9, 1),
            (9, 2),
        ]
        GigaBrain07Sampler.ranks = []
        GigaBrain07Sampler.wrong_rank_one = False
        self.context = SimpleNamespace(
            data_cfg=GigaBrain07DataConfig(),
            loader=SimpleNamespace(
                dataset=_FakeDataset(self.identities),
                sampler=GigaBrain07Sampler(
                    9,
                    batch_size=1,
                    num_replicas=2,
                    rank=0,
                    shuffle=True,
                    seed=1,
                    drop_last=False,
                ),
            ),
            torch=_FakeTorch(),
        )
        GigaBrain07Sampler.ranks = []
        modules = {}
        for name in (
            "loongforge",
            "loongforge.embodied",
            "loongforge.embodied.data",
            "loongforge.embodied.data.datasets",
            "loongforge.embodied.data.datasets.giga_brain07",
            "loongforge.embodied.data.datasets.giga_brain07.samplers",
        ):
            modules[name] = ModuleType(name)
        modules[
            "loongforge.embodied.data.datasets.giga_brain07.samplers"
        ].GigaBrain07Sampler = GigaBrain07Sampler
        self.modules = mock.patch.dict(sys.modules, modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.native = mock.patch.object(
            collector, "_native_context", return_value=self.context
        )
        self.native.start()
        self.addCleanup(self.native.stop)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_data_probe_materializes_every_frozen_rank(self) -> None:
        contract = _contract(self.root, world_size=2)
        output = self.root / "data-output"

        collector._data(contract, self.root, output)

        self.assertEqual(GigaBrain07Sampler.ranks, [0, 1])
        self.assertEqual(
            json.loads((output / "samples.json").read_text()),
            contract["training"]["sample_ids_by_rank"],
        )

    def test_split_sampler_receives_dataset_and_accumulation(self):
        self.context.split_layout = True
        name = "loongforge.data.embodied.giga_brain07.samplers"
        module = ModuleType(name)
        def build(dataset, *, gradient_accumulation_steps, **kwargs):
            self.assertIs(dataset, self.context.loader.dataset)
            self.assertEqual(gradient_accumulation_steps, 1)
            return GigaBrain07Sampler(len(dataset), drop_last=False, **kwargs)
        module.GigaBrain07Sampler = build
        with mock.patch.dict(sys.modules, {name: module}):
            collector._data(_contract(self.root, world_size=2), self.root, self.root / "split")
        self.assertEqual(GigaBrain07Sampler.ranks, [0, 1])

    def test_single_rank_split_uses_built_dataloader_and_its_batches(self):
        from dataclasses import dataclass

        self.context.split_layout = True
        contract = _contract(self.root)
        existing_sampler = self.context.loader.sampler
        datasets = self.context.loader.dataset
        torch = self.context.torch

        @dataclass
        class PreparedBatch:
            data: dict

        class BuiltLoader:
            sampler = existing_sampler

            def __iter__(self):
                for index in range(3):
                    item = datasets[index]
                    yield PreparedBatch({
                        "action": torch.stack([item["action"]]),
                        "debug_episode_index": [item["debug_episode_index"]],
                        "debug_frame_index": [item["debug_frame_index"]],
                    })

        self.context.loader = BuiltLoader()
        output = self.root / "split-single"
        collector._data(contract, self.root, output)
        self.assertEqual(GigaBrain07Sampler.ranks, [])
        self.assertEqual(json.loads((output / "samples.json").read_text()),
                         contract["training"]["sample_ids_by_rank"])

    def test_data_probe_detects_nonzero_rank_drift(self) -> None:
        GigaBrain07Sampler.wrong_rank_one = True
        contract = _contract(self.root, world_size=2)
        output = self.root / "data-output"

        with self.assertRaisesRegex(
            collector.CollectorError, "rank 1 dataloader samples"
        ):
            collector._data(contract, self.root, output)

        self.assertFalse((output / "samples.json").exists())


class TargetCollectorObservationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.contract = _contract(self.root, world_size=2)
        self.observations = self.root / "observations"
        self.output = self.root / "output"
        self.output.mkdir()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _capture(
        self,
        *,
        ranks: tuple[int, ...] | None = None,
        sample_overrides: dict[tuple[int, int], list[str]] | None = None,
        training_overrides: dict[int, dict] | None = None,
    ) -> None:
        training = self.contract["training"]
        world_size = training["world_size"]
        samples = training["sample_ids_by_rank"]
        self.observations.mkdir(exist_ok=True)
        for rank in ranks if ranks is not None else tuple(range(world_size)):
            rank_training = {
                key: value
                for key, value in training.items()
                if key != "sample_ids_by_rank"
            }
            if training_overrides and rank in training_overrides:
                rank_training = training_overrides[rank]
            capture = target_capture.TargetCapture(
                self.observations,
                rank_training,
                {
                    name: entry["path"]
                    for name, entry in self.contract["assets"].items()
                },
                rank=rank,
                world_size=world_size,
            )
            for step in range(training["steps"]):
                identities = (
                    list(sample_overrides[(rank, step)])
                    if sample_overrides and (rank, step) in sample_overrides
                    else [samples[str(rank)][step]]
                )
                loss = 0.125 + rank / 10 + step / 1000
                capture.record_step(step, identities, loss)
            capture.finalize()

    def test_publishes_all_rank_observations_and_unrounded_losses(self) -> None:
        self._capture()

        metric_count, sample_count = collector._publish_observations(
            self.contract, self.observations, self.output
        )

        self.assertEqual(metric_count, 6)
        self.assertEqual(sample_count, 6)
        rows = [
            json.loads(line)
            for line in (self.output / "metrics.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [(row["step"], row["rank"]) for row in rows],
            [(step, rank) for step in range(3) for rank in range(2)],
        )
        self.assertEqual(rows[1]["metrics"]["total_loss"], 0.225)
        self.assertEqual(rows[5]["metrics"]["total_loss"], 0.227)
        self.assertEqual(
            json.loads((self.output / "samples.json").read_text()),
            self.contract["training"]["sample_ids_by_rank"],
        )
        self.assertEqual(
            json.loads((self.output / "effective.json").read_text()),
            {
                "training": self.contract["training"],
                "assets": {
                    key: value["sha256"]
                    for key, value in self.contract["assets"].items()
                },
            },
        )

    def test_missing_nonzero_rank_blocks_publication(self) -> None:
        self._capture(ranks=(0,))

        with self.assertRaisesRegex(collector.CollectorError, "missing=.*rank-0001"):
            collector._publish_observations(
                self.contract, self.observations, self.output
            )

        for name in ("metrics.jsonl", "samples.json", "effective.json"):
            self.assertFalse((self.output / name).exists())

    def test_nonzero_rank_sample_drift_blocks_publication(self) -> None:
        self._capture(
            sample_overrides={(1, 1): ["episode:99:frame:99"]}
        )

        with self.assertRaisesRegex(
            collector.CollectorError, "rank 1 consumed-sample drift"
        ):
            collector._publish_observations(
                self.contract, self.observations, self.output
            )

        self.assertFalse((self.output / "metrics.jsonl").exists())
        self.assertFalse((self.output / "samples.json").exists())
        self.assertFalse((self.output / "effective.json").exists())

    def test_nonzero_rank_effective_config_drift_blocks_publication(self) -> None:
        changed = {
            key: value
            for key, value in self.contract["training"].items()
            if key != "sample_ids_by_rank"
        }
        changed["optimizer"] = {
            **changed["optimizer"],
            "config": {
                **changed["optimizer"]["config"],
                "lr": 3.0e-5,
            },
        }
        self._capture(training_overrides={1: changed})

        with self.assertRaisesRegex(
            collector.CollectorError,
            "rank 1 training drift at training.optimizer.config.lr",
        ):
            collector._publish_observations(
                self.contract, self.observations, self.output
            )

        self.assertFalse((self.output / "metrics.jsonl").exists())

    def test_incomplete_optimizer_step_blocks_publication(self) -> None:
        self._capture()
        path = self.observations / "rank-0001.json"
        payload = json.loads(path.read_text())
        payload["steps"][2]["optimizer_step_completed"] = False
        path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaisesRegex(
            collector.CollectorError, "did not complete optimizer.step"
        ):
            collector._publish_observations(
                self.contract, self.observations, self.output
            )

    def test_logs_are_never_used_as_observation_fallback(self) -> None:
        self.observations.mkdir()
        (self.root / "train.log").write_text(
            "[rank 0][step 1] total_loss=0.1\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(collector.CollectorError, "missing=.*rank-0000"):
            collector._publish_observations(
                self.contract, self.observations, self.output
            )


class TargetCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.asset = self.root / "asset"
        self.asset.write_text("fixture\n", encoding="utf-8")
        self.training = {
            key: value
            for key, value in _contract(self.root)["training"].items()
            if key != "sample_ids_by_rank"
        }
        self.training["steps"] = 1

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_launcher_environment(self):
        env = {target_capture.OBSERVATION_ENV: str(self.root), "RANK": "7", "WORLD_SIZE": "8"}
        with mock.patch.dict(os.environ, env, clear=True):
            capture = target_capture.TargetCapture.from_environment(
                {**self.training, "world_size": 8}, {"checkpoint": self.asset})
            self.assertEqual((capture.rank, capture.world_size), (7, 8))
        for name, value in (("RANK", " 0"), ("WORLD_SIZE", "1.0"), ("RANK", "8"),
                            ("WORLD_SIZE", "0"), ("WORLD_SIZE", "9")):
            with self.subTest(name=name, value=value), mock.patch.dict(os.environ, {**env, name: value}):
                with self.assertRaises(target_capture.TargetCaptureError):
                    target_capture.TargetCapture.from_environment(
                        {**self.training, "world_size": 8}, {"checkpoint": self.asset})

    def test_attach_observes_forward_backward_and_completed_optimizer(self) -> None:
        calls = []
        optimizer = mock.Mock()
        accelerator = mock.Mock()
        trainer = mock.Mock()
        trainer.cur_step = 1
        trainer.process_index = 0
        trainer.num_processes = 1
        trainer.gradient_accumulation_steps = 1
        trainer.optimizer = optimizer
        trainer.accelerator = accelerator
        accelerator.sync_gradients = True
        trainer.forward_step = lambda batch: calls.append("forward")
        optimizer.step = lambda: calls.append("optimizer")
        accelerator.backward = lambda loss: calls.append("backward")
        optimizer.step_was_skipped = False

        capture = target_capture.TargetCapture(
            self.root / "observations",
            self.training,
            {"checkpoint": self.asset},
            rank=0,
            world_size=1,
        )
        capture.attach_giga_brain(trainer)
        trainer.forward_step({"index": [7]})
        trainer.accelerator.backward(0.123456789012345)
        trainer.optimizer.step()
        path = capture.finalize()

        self.assertEqual(calls, ["forward", "backward", "optimizer"])
        observed = json.loads(path.read_text())
        self.assertEqual(
            observed["steps"],
            [
                {
                    "sample_ids": ["7"],
                    "step": 0,
                    "total_loss": 0.123456789012345,
                    "optimizer_step_completed": True,
                }
            ],
        )

    def test_attach_records_only_the_synchronized_accumulation_loss(self) -> None:
        optimizer = mock.Mock()
        accelerator = mock.Mock()
        trainer = mock.Mock()
        trainer.cur_step = 1
        trainer.process_index = 0
        trainer.num_processes = 1
        trainer.gradient_accumulation_steps = 2
        trainer.optimizer = optimizer
        trainer.accelerator = accelerator
        accelerator.sync_gradients = False
        trainer.forward_step = lambda batch: None
        optimizer.step = lambda: None
        optimizer.step_was_skipped = False
        training = {**self.training, "gradient_accumulation_steps": 2}

        capture = target_capture.TargetCapture(
            self.root / "accumulated-observations",
            training,
            {"checkpoint": self.asset},
            rank=0,
            world_size=1,
        )
        capture.attach_giga_brain(trainer)
        trainer.forward_step({"index": [1]})
        trainer.accelerator.backward(0.25)
        accelerator.sync_gradients = True
        trainer.forward_step({"index": [2]})
        trainer.accelerator.backward(0.5)
        trainer.optimizer.step()
        observed = json.loads(capture.finalize().read_text())

        self.assertEqual(
            observed["steps"][0]["sample_ids"],
            ["1", "2"],
        )
        self.assertEqual(observed["steps"][0]["total_loss"], 0.5)


if __name__ == "__main__":
    unittest.main()
