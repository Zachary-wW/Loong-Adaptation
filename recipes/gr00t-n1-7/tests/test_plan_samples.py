"""Exercise the preparation CLI with synthetic data and native boundaries."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import textwrap
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import test_dataset_view
from test_sample_order import DataLoader, Trainer


RECIPE = str(Path(__file__).resolve().parents[1])
with patch.object(sys, "path", [RECIPE, *sys.path]):
    import plan_samples
    from prepare_config import ENTRY, SHELL, sha256
    from sample_order import SampleContext, SamplePlan


class PlanTests(unittest.TestCase):
    def setUp(self):
        fixture = test_dataset_view.DatasetViewTests("test_references_payloads_and_writes_only_physical_metadata_copy")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.upstream = fixture.root / "upstream"
        self.config = fixture.root / "export"
        self.config.mkdir()
        self.training_output = fixture.root / "training"
        self.output = fixture.root / "samples.json"
        self.training_output.mkdir()
        modality = self.config / "modality.json"
        modality.write_bytes(fixture.config.read_bytes())

        package = self.upstream / "gr00t"
        package.mkdir(parents=True)
        sources = {}
        for name, content in (
            (SHELL, b"exit 19"), (ENTRY, b"raise RuntimeError('launcher ran')"),
            ("gr00t/__init__.py", b""), ("gr00t/configs/base_config.py", b"# synthetic"),
            ("examples/fixture.py", b"raise RuntimeError('modality source ran')"),
        ):
            path = self.upstream / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            sources[str(path)] = sha256(content)

        self.document = {
            "embodiment_tag": "new_embodiment",
            "training": dict(
                batch_size=None, global_batch_size=2, num_gpus=1, gradient_accumulation_steps=1,
                optim="adamw_torch", dataloader_num_workers=4, remove_unused_columns=False,
                use_wandb=False, eval_strategy="no", max_steps=10_000, experiment_name=None,
                output_dir=str(self.training_output), start_from_checkpoint="fixture/base",
            ),
            "data": dict(
                datasets=[{"dataset_paths": [str(fixture.dataset)], "embodiment_tag": "new_embodiment",
                           "mix_ratio": 1.0, "dataset_type": "physical_embodiment", "val_dataset_path": None}],
                seed=42, multiprocessing_context="fork", allow_padding=False, shard_size=8,
                episode_sampling_rate=0.1, num_shards_per_epoch=100, download_cache=False,
                mode="single_turn", mock_dataset_mode=False,
            ),
            "model": {"use_relative_action": True},
            "summary": {"per_device_train_batch_size": 2, "effective_batch_size": 2},
        }
        common = {key: self.document["training"][key] for key in (
            "global_batch_size", "num_gpus", "gradient_accumulation_steps", "dataloader_num_workers",
            "use_wandb", "max_steps", "experiment_name", "output_dir",
        )}
        self.provenance = {
            "scope": "validated before experiment.run; no training or checkpoint loading",
            "upstream_root": str(self.upstream),
            "argv": [ENTRY],
            "native_cli_values": {
                **common, "dataset_path": str(fixture.dataset), "embodiment_tag": "new_embodiment",
                "modality_config_path": str(self.upstream / "examples/fixture.py"),
                "base_model_path": "fixture/base", "shard_size": 8,
                "episode_sampling_rate": 0.1, "num_shards_per_epoch": 100,
            },
            "launcher_env_overrides": {},
            "cli_sources": {},
            "config_dataclass_defaults": {"data": {"seed": 42, "allow_padding": False}},
            "source_sha256": sources,
            "package_versions": plan_samples.package_versions(),
        }
        self.write_export()
        package_files = {p.relative_to(self.upstream).as_posix(): p.read_bytes()
                         for p in (self.upstream / "gr00t").rglob("*.py")}
        reviewed = patch.multiple(
            plan_samples, GROOT_PACKAGE_SHA256=plan_samples.source_digest(package_files),
            SHELL_SHA256=sources[str(self.upstream / SHELL)],
            ENTRY_SHA256=sources[str(self.upstream / ENTRY)],
        )
        reviewed.start()
        self.addCleanup(reviewed.stop)

    def write_export(self):
        for name, value in (("config.json", self.document), ("provenance.json", self.provenance)):
            (self.config / name).write_text(json.dumps(value))

    def invoke(self, *extra):
        return plan_samples.main([
            "--config", str(self.config), "--dataset", str(self.fixture.dataset),
            "--steps", "1", "--output", str(self.output), *extra,
        ])

    def test_plan_uses_private_metadata_only_and_publishes_order_after_cleanup(self):
        original = self.fixture.absolute.read_bytes()
        seen = []

        def collect(view, runtime, steps, **_):
            self.assertEqual(steps, 1)
            self.assertTrue(view.is_relative_to(runtime))
            self.assertEqual({p.name for p in view.iterdir()}, {"meta"})
            self.assertFalse((view / "meta/stats.json").samefile(self.fixture.absolute))
            self.assertFalse(self.output.exists())
            seen.append(view)
            plan = SamplePlan((("episode:4:frame:2", "episode:1:frame:9"),))
            context = SampleContext(
                dataset_path=view, embodiment="new_embodiment", seed=42, micro_batch_size=2,
                num_workers=4, shard_size=8, episode_sampling_rate=0.1,
                num_shards_per_epoch=100, action_delta_indices=(0, 1), allow_padding=False,
            )
            return plan, context

        with patch.object(plan_samples, "_collect", collect), redirect_stdout(StringIO()):
            self.assertEqual(self.invoke(), 0)

        self.assertFalse(seen[0].exists())
        self.assertEqual(self.fixture.absolute.read_bytes(), original)
        result = json.loads(self.output.read_text())
        self.assertEqual(result["sample_ids_by_rank"], {"0": ["episode:4:frame:2", "episode:1:frame:9"]})
        self.assertEqual((result["start_step"], result["steps"]), (0, 1))
        self.assertEqual(result["sample_context"]["dataset_path"], str(self.fixture.dataset))
        self.assertEqual(result["sample_context"]["num_workers"], 4)
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)
        self.assertEqual(result["config_sha256"]["config.json"], sha256((self.config / "config.json").read_bytes()))


    def refusal(self, pattern, *extra):
        errors = StringIO()
        with patch.object(plan_samples, "_collect", side_effect=AssertionError("native boundary reached")) as collect:
            with redirect_stderr(errors):
                self.assertEqual(self.invoke(*extra), 1)
            collect.assert_not_called()
        self.assertRegex(errors.getvalue(), pattern)
        self.assertFalse(self.output.exists())

    def test_modified_upstream_cannot_run_even_if_the_recorded_hash_is_changed(self):
        altered = self.upstream / "gr00t/configs/base_config.py"
        altered.write_text("raise RuntimeError('untrusted source ran')")
        self.provenance["source_sha256"][str(altered)] = sha256(altered.read_bytes())
        self.write_export()
        self.refusal("reviewed version")

    def test_mismatched_modality_source_and_resume_flags_are_refused(self):
        source = self.upstream / "examples/fixture.py"
        source.write_text("raise RuntimeError('changed modality ran')")
        self.refusal("source digest mismatch")
        source.write_text("raise RuntimeError('modality source ran')")
        self.provenance["argv"].append("--resume-from-checkpoint")
        self.write_export()
        self.refusal("resume option")

    def test_rejects_checkpoint_and_effective_config_drift(self):
        checkpoint = self.training_output / "checkpoint-17"
        checkpoint.mkdir()
        self.refusal("old progress")
        checkpoint.rmdir()
        self.document["training"]["dataloader_num_workers"] = 0
        self.write_export()
        self.refusal("dataloader_num_workers")
        self.document["training"]["dataloader_num_workers"] = 4
        self.provenance["launcher_env_overrides"] = {"NUM_GPUS": "0"}
        self.write_export()
        self.refusal("invalid launcher override")

    def test_rejects_an_output_in_the_dataset_and_never_overwrites_existing_output(self):
        output = self.fixture.dataset / "protected.json"
        previous = self.output
        self.output = output
        self.refusal("inside an input directory")
        self.output = previous
        self.output.write_text("previous")
        with patch.object(plan_samples, "_collect") as collect, redirect_stderr(StringIO()):
            self.assertEqual(self.invoke(), 1)
            collect.assert_not_called()
        self.assertEqual(self.output.read_text(), "previous")

    def test_derived_statistics_are_bound_to_copied_metadata_and_cleaned(self):
        from preflight import inspect_inputs, write_derived

        metadata = json.loads(self.fixture.relative.read_text())
        metadata["__fingerprints__"] = {"arm": {"digest": "fixture"}}
        self.fixture.relative.write_text(json.dumps(metadata))
        sources = {}
        _, original = inspect_inputs(self.fixture.dataset, self.config / "modality.json", sources)
        derived = write_derived(self.fixture.root / "derived", self.fixture.dataset, original, sources)
        self.refusal("explicit derived_stats")

        def collect(view, runtime, steps, **_):
            installed = view / "meta/relative_stats.json"
            self.assertEqual(installed.read_bytes(), (derived / installed.name).read_bytes())
            self.assertFalse(installed.samefile(derived / installed.name))
            raise ValueError("native failed after staging")

        with patch.object(plan_samples, "_collect", collect), redirect_stderr(StringIO()) as error:
            self.assertEqual(self.invoke("--derived-stats", str(derived)), 1)
        self.assertIn("native failed after staging", error.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.fixture.root.glob(".gr00t-plan-*")))
        self.assertEqual(json.loads(self.fixture.relative.read_text()), metadata)

    def test_staged_factory_and_native_loader_seams_run_without_model_or_launcher(self):
        files = {
            "gr00t/configs/base_config.py": """
                from dataclasses import make_dataclass

                def record(values):
                    return make_dataclass("Record", values.keys())(**values)

                class Config:
                    def __init__(self):
                        self.data = record({"seed": 42, "allow_padding": False})

                    def load_dict(self, data):
                        values = data["data"].copy()
                        values["datasets"] = [record(row) for row in values["datasets"]]
                        values["modality_configs"] = {}
                        self.data = record(values)
                        self.training = record(data["training"])
                        self.model = record(data["model"])
                        return self

                    def validate(self):
                        assert self.data.modality_configs["new_embodiment"]["action"].delta_indices == [0, 1]
            """,
            "gr00t/configs/data/embodiment_configs.py": "MODALITY_CONFIGS = {}",
            "gr00t/data/utils.py": """
                from dataclasses import make_dataclass

                def parse_modality_configs(config):
                    return {tag: {key: make_dataclass("Modality", opts.keys())(**opts)
                                  for key, opts in fields.items()} for tag, fields in config.items()}
            """,
            "gr00t/data/embodiment_tags.py": """
                from enum import Enum

                class EmbodimentTag(Enum):
                    NEW_EMBODIMENT = "new_embodiment"

                    @classmethod
                    def resolve(cls, tag):
                        return cls(tag.lower())
            """,
            "gr00t/experiment/trainer.py": """
                from test_sample_order import Trainer

                class Gr00tTrainer(Trainer):
                    def train(self):
                        raise AssertionError("train reached")

                    training_step = compute_loss = train
            """,
            "gr00t/experiment/experiment.py": "raise AssertionError('experiment imported')",
            "gr00t/model/__init__.py": "raise AssertionError('model imported')",
            "gr00t/data/dataset/lerobot_episode_loader.py": "from test_sample_order import EpisodeLoader as LeRobotEpisodeLoader",
            "gr00t/data/dataset/sharded_single_step_dataset.py": "from test_sample_order import SingleStepDataset as ShardedSingleStepDataset",
            "gr00t/data/dataset/sharded_mixture_dataset.py": "from test_sample_order import Mixture as ShardedMixtureDataset",
            "gr00t/data/dataset/factory.py": """
                import importlib
                from pathlib import Path
                from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
                from .sharded_mixture_dataset import ShardedMixtureDataset
                from gr00t.experiment.trainer import Gr00tTrainer

                class DatasetFactory:
                    def __init__(self, config):
                        self.config = config

                    def build(self, sink):
                        for name in ("gr00t.experiment.experiment", "gr00t.model"):
                            try:
                                importlib.import_module(name)
                            except ModuleNotFoundError:
                                pass
                            else:
                                raise AssertionError(f"unsafe native module available: {name}")
                        try:
                            Gr00tTrainer.train(None)
                        except RuntimeError as error:
                            assert "training" in str(error)
                        else:
                            raise AssertionError("trainer not locked")
                        config = self.config
                        spec, = config.data.datasets
                        root = Path(spec.dataset_paths[0])
                        assert {p.name for p in root.iterdir()} == {"meta"}
                        assert MODALITY_CONFIGS[spec.embodiment_tag] == config.data.modality_configs[spec.embodiment_tag]
                        sink.set_statistics({spec.embodiment_tag: {"relative_action": {}}})
                        mix = ShardedMixtureDataset()
                        ds, = mix.datasets
                        ds.dataset_path = root
                        ds.episode_loader = type(ds.episode_loader)()
                        ds.episode_loader.dataset_path = root
                        return mix, None
            """,
        }
        for name, content in files.items():
            path = self.upstream / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(content))
        self.provenance["source_sha256"][str(self.upstream / "gr00t/configs/base_config.py")] = sha256(
            (self.upstream / "gr00t/configs/base_config.py").read_bytes()
        )
        self.write_export()
        sources = {p.relative_to(self.upstream).as_posix(): p.read_bytes()
                   for p in (self.upstream / "gr00t").rglob("*.py")}

        def blocked(*_args):
            raise AssertionError("original torch weight or CUDA loader ran")

        torch = ModuleType("torch")
        torch.cuda = SimpleNamespace(is_initialized=lambda: False, _lazy_init=blocked)
        torch.distributed = SimpleNamespace(is_initialized=lambda: False)
        torch.set_num_threads = lambda count: self.assertEqual(count, 1)
        torch.load = blocked
        data = ModuleType("torch.utils.data")
        data.DataLoader = DataLoader
        with patch.dict(sys.modules, {"torch": torch, "torch.utils.data": data}), patch.object(
            plan_samples, "GROOT_PACKAGE_SHA256", plan_samples.source_digest(sources)
        ), redirect_stdout(StringIO()):
            self.assertEqual(self.invoke(), 0)
        self.assertEqual(json.loads(self.output.read_text())["sample_ids_by_rank"],
                         {"0": ["episode:7:frame:0", "episode:7:frame:1"]})
        self.assertTrue(Trainer.last_loader.iterator.closed)
        self.assertIs(torch.cuda._lazy_init, blocked)


    def test_refuses_seed_and_pinned_so100_modality_drift(self):
        self.document["data"]["seed"] = 99
        self.write_export()
        self.refusal("seed")
        self.document["data"]["seed"] = 42
        self.write_export()
        source = self.upstream / "examples/fixture.py"
        with patch.object(plan_samples, "SO100_SOURCE_SHA256", sha256(source.read_bytes())):
            self.refusal("reviewed native SO100")

    def test_plan_output_window_and_source_privacy_do_not_depend_on_the_factory_result(self):
        def collect(view, runtime, steps, **_):
            context = SampleContext(
                dataset_path=view, embodiment="new_embodiment", seed=42, micro_batch_size=2,
                num_workers=4, shard_size=8, episode_sampling_rate=0.1,
                num_shards_per_epoch=100, action_delta_indices=(0, 1), allow_padding=False,
            )
            return SamplePlan((("episode:0:frame:0",),)), context

        with patch.object(plan_samples, "_collect", collect), redirect_stderr(StringIO()) as error:
            self.assertEqual(self.invoke(), 1)
        self.assertIn("incomplete window", error.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.fixture.root.glob(".gr00t-plan-*")))
