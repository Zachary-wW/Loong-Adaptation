import hashlib
import os
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import textwrap
import unittest


RECIPE = Path(__file__).resolve().parents[1]


class PrepareConfigTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.upstream = self.root / "upstream"
        self.output = self.root / "prepare"
        self.training_output = self.root / "training output"
        self.modality = self.write("examples/fixture_modality.py", """
            from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

            MODALITY_CONFIGS["fixture"] = {
                "state": dict(modality_keys=["arm"], delta_indices=[0]),
                "action": dict(modality_keys=["arm"], delta_indices=[0, 1]),
            }
        """)
        self.shell = self.write("examples/finetune.sh", """
            set -euo pipefail
            test "$1" = --base-model-path
            base=$2
            test "$3" = --dataset-path
            dataset=$4
            test "$5" = --embodiment-tag
            tag=$6
            test "$7" = --output-dir
            output=$8
            test "$9" = --modality-config-path
            modality=${10}
            shift 10
            exec python gr00t/experiment/launch_finetune.py \
                --base_model_path "$base" --dataset_path "$dataset" \
                --embodiment_tag "$tag" --output_dir "$output" \
                --modality_config_path "$modality" --num_gpus "$NUM_GPUS" \
                --max_steps "${MAX_STEPS:-27}" "${@:2}"
        """)
        for package in ("gr00t", "gr00t/configs", "gr00t/configs/data"):
            self.write(f"{package}/__init__.py", "")
        self.write("gr00t/configs/data/embodiment_configs.py", """
            MODALITY_CONFIGS = {"stock": {}}
        """)
        self.write("gr00t/experiment/experiment.py", "raise RuntimeError('trainer imported')")
        self.write("tyro.py", """
            import argparse
            from dataclasses import fields

            def cli(cls, **kwargs):
                parser = argparse.ArgumentParser()
                for field in fields(cls):
                    parser.add_argument("--" + field.name, type=field.type, default=field.default)
                return cls(**vars(parser.parse_args()))
        """)
        self.launcher = self.write("gr00t/experiment/launch_finetune.py", """
            from dataclasses import dataclass
            from enum import Enum
            import importlib
            import os
            from pathlib import Path
            from types import SimpleNamespace
            import sys

            import tyro
            from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
            from gr00t.experiment.experiment import run

            @dataclass
            class FinetuneConfig:
                base_model_path: str = ""
                dataset_path: str = ""
                embodiment_tag: str = ""
                modality_config_path: str = ""
                output_dir: str = ""
                num_gpus: int = 1
                max_steps: int = 30
                gradient_accumulation_steps: int = 2
                use_wandb: bool = False

            class Representation(Enum):
                ABSOLUTE = "absolute"

            class ActionType(Enum):
                NON_EEF = "non_eef"

            class ActionFormat(Enum):
                DEFAULT = "default"

            @dataclass
            class Modality:
                modality_keys: list
                delta_indices: list
                action_configs: list | None = None

            @dataclass
            class Dataset:
                dataset_paths: list
                embodiment_tag: str

            @dataclass
            class Data:
                datasets: list
                modality_configs: dict
                seed: int = 31

            @dataclass
            class Model:
                model_name: str = "fixture-backbone"

            @dataclass
            class Training:
                num_gpus: int
                max_steps: int
                gradient_accumulation_steps: int
                output_dir: str
                use_wandb: bool
                start_from_checkpoint: str
                global_batch_size: int = 12
                batch_size: int | None = None
                optim: str = "fixture-optim"
                lr_scheduler_type: str = "fixture-scheduler"
                bf16: bool = True
                fp16: bool = False
                tf32: bool = True

            class Config:
                def validate(self):
                    tag = self.data.datasets[0].embodiment_tag
                    if tag not in self.data.modality_configs:
                        raise ValueError("unregistered fixture embodiment")
                    self.data.modality_configs[tag]["action"].action_configs = [
                        {"rep": Representation.ABSOLUTE, "type": ActionType.NON_EEF,
                         "format": ActionFormat.DEFAULT}
                    ]

            assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
            assert os.environ["WANDB_MODE"] == "disabled"
            args = tyro.cli(FinetuneConfig)
            modality = Path(args.modality_config_path)
            sys.path.append(str(modality.parent))
            importlib.import_module(modality.stem)
            config = Config()
            config.model = Model()
            config.data = Data(
                [Dataset([args.dataset_path], args.embodiment_tag.lower())],
                {k: {name: Modality(**v) for name, v in spec.items()}
                 for k, spec in MODALITY_CONFIGS.items()},
            )
            config.training = Training(
                args.num_gpus, args.max_steps, args.gradient_accumulation_steps,
                args.output_dir, args.use_wandb, args.base_model_path
            )
            run(config)
            raise RuntimeError("continued after run boundary")
        """)
        self.shell_digest = hashlib.sha256(self.shell.read_bytes()).hexdigest()
        self.launcher_digest = hashlib.sha256(self.launcher.read_bytes()).hexdigest()

    def write(self, name, source):
        path = self.upstream / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")
        return path

    def run_cli(self, *extra, tag="FIXTURE"):
        # Replace only the reviewed entrypoint identities with offline fixture identities.
        bootstrap = """
import runpy, sys
entry = runpy.run_path(sys.argv[1])
main = entry["main"]
main.__globals__["SHELL_SHA256"] = sys.argv[2]
main.__globals__["ENTRY_SHA256"] = sys.argv[3]
sys.argv = sys.argv[4:]
raise SystemExit(main())
"""
        return subprocess.run(
            [
                sys.executable, "-I", "-B", "-c", bootstrap,
                str(RECIPE / "prepare_config.py"), self.shell_digest, self.launcher_digest,
                "prepare_config.py", "--upstream-root", str(self.upstream),
                "--modality-config", str(self.modality), "--embodiment-tag", tag,
                "--base-model-path", "fixture weights", "--dataset-path", "fixture dataset",
                "--training-output-dir", str(self.training_output),
                "--output", str(self.output), *extra,
            ],
            capture_output=True, text=True, check=False,
        )

    def load(self, name):
        return json.loads((self.output / name).read_text(encoding="utf-8"))

    def test_exports_validated_modalities_and_native_configuration(self):
        result = self.run_cli("--set", "MAX_STEPS=8", "--", "--gradient_accumulation_steps", "3")
        self.assertEqual(result.returncode, 0, result.stderr)
        modality = self.load("modality.json")
        self.assertEqual(modality["action"]["action_configs"], [
            {"rep": "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT"},
        ])
        self.assertEqual(modality["action"]["delta_indices"], [0, 1])
        config = self.load("config.json")
        self.assertEqual(config["data"]["datasets"][0]["dataset_paths"], ["fixture dataset"])
        self.assertEqual(config["model"]["model_name"], "fixture-backbone")
        self.assertEqual(config["training"]["max_steps"], 8)
        self.assertEqual(config["training"]["gradient_accumulation_steps"], 3)
        self.assertEqual(config["summary"]["effective_batch_size"], 36)
        self.assertFalse(config["training"]["use_wandb"])
        self.assertFalse(self.training_output.exists())
        source = self.load("provenance.json")
        self.assertEqual(source["argv"][0], "gr00t/experiment/launch_finetune.py")
        self.assertIn("fixture weights", source["argv"])
        self.assertEqual(source["native_cli_defaults"]["max_steps"], 30)
        self.assertIn("27", source["launcher_default_argv"])
        self.assertEqual(source["cli_sources"]["max_steps"], "launcher_env:MAX_STEPS")
        self.assertEqual(source["cli_sources"]["gradient_accumulation_steps"], "extra_argv")
        self.assertEqual(source["source_sha256"][str(self.launcher.resolve())], self.launcher_digest)

    def test_provenance_ignores_unrelated_dynamic_modules(self):
        unrelated = self.write("unrelated.py", "# unrelated fixture source")
        with self.modality.open("a", encoding="utf-8") as file:
            file.write(textwrap.dedent(f"""
                import sys
                from types import ModuleType

                class DynamicProxy:
                    def __getattr__(self, name):
                        raise AssertionError("unrelated proxy attribute was accessed")

                ops = ModuleType("fixture_dependency.ops")
                ops.__file__ = "_ops.py"
                sys.modules[ops.__name__] = ops
                sys.modules["fixture_dependency.proxy"] = DynamicProxy()
                other = ModuleType("fixture_dependency.other")
                other.__file__ = {str(unrelated)!r}
                sys.modules[other.__name__] = other
            """))

        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        files = self.load("provenance.json")["source_sha256"]
        self.assertNotIn(str(unrelated.resolve()), files)
        self.assertIn(str(self.modality.resolve()), files)
        self.assertIn(str((self.upstream / "gr00t/configs/data/embodiment_configs.py").resolve()), files)

    def test_provenance_refuses_unverifiable_gr00t_sources(self):
        original = self.modality.read_text(encoding="utf-8")
        outside = self.root / "outside.py"
        outside.write_text("# source outside the checkout", encoding="utf-8")
        cases = (
            (None, "has no absolute source file"),
            (str(self.upstream / "gr00t/missing.py"), "missing.py"),
            (str(outside), "loaded outside the supplied root"),
        )
        for index, (filename, reason) in enumerate(cases):
            with self.subTest(filename=filename):
                self.output = self.root / f"rejected-source-{index}"
                self.modality.write_text(original + textwrap.dedent(f"""
                    import sys
                    from types import ModuleType

                    extra = ModuleType("gr00t.extra")
                    extra.__file__ = {filename!r}
                    sys.modules[extra.__name__] = extra
                """), encoding="utf-8")
                self.assert_refused(self.run_cli(), reason)

    def test_exported_modality_is_a_preflight_input(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        meta = self.root / "dataset" / "meta"
        meta.mkdir(parents=True)
        columns = ("observation.state", "action")
        inputs = {
            "modality": {
                group: {"arm": {"start": 0, "end": 1}} for group in ("state", "action")
            },
            "info": {"features": {key: {"dtype": "float32", "shape": [1]} for key in columns}},
            "stats": {
                key: {stat: [0] for stat in ("mean", "std", "min", "max", "q01", "q99")}
                for key in columns
            },
        }
        for name, value in inputs.items():
            (meta / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", str(RECIPE / "preflight.py"),
             "--dataset", str(meta.parent), "--modality-config", str(self.output / "modality.json")],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_explicit_inputs_keep_shell_characters_literal(self):
        destination = self.modality.parent / "$(false) with spaces" / self.modality.name
        destination.parent.mkdir()
        self.modality = self.modality.rename(destination)
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.modality.resolve()), self.load("provenance.json")["argv"])

    def test_refuses_changed_entrypoints_before_evaluating_them(self):
        for path in (self.shell, self.launcher):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b"\n# unreviewed change\n")
                self.assert_refused(self.run_cli(), "unsupported upstream entrypoint")
                path.write_bytes(original)

    def test_reports_a_launcher_failure_when_capture_cannot_reach_exec(self):
        self.shell.write_text("printf 'fixture launcher diagnostic\\n' >&2\nexit 9\n",
                              encoding="utf-8")
        self.shell_digest = hashlib.sha256(self.shell.read_bytes()).hexdigest()
        self.assert_refused(self.run_cli(), "fixture launcher diagnostic")

    def test_refuses_protected_native_overrides(self):
        for flag in ("--num-gpus=2", "--use_wandb", "--dataset_path=elsewhere"):
            with self.subTest(flag=flag):
                self.assert_refused(self.run_cli("--", flag), "extra arguments")

    def test_refuses_native_parse_and_validation_failures(self):
        self.assert_refused(self.run_cli("--", "--unknown-native-flag"), "native parser exited")
        self.assert_refused(self.run_cli(tag="UNKNOWN"), "unregistered fixture embodiment")

    def test_refuses_fallback_to_a_native_modality(self):
        self.assert_refused(self.run_cli(tag="STOCK"), "already registered")

    def test_blocks_python_socket_even_if_modality_suppresses_failure(self):
        with self.modality.open("a", encoding="utf-8") as file:
            file.write("\nimport socket\ntry:\n    socket.socket()\nexcept RuntimeError:\n    pass\n")
        self.assert_refused(self.run_cli(), "offline preparation blocked socket.")

    def test_import_can_probe_ipv6_loopback_without_opening_a_port(self):
        with self.modality.open("a", encoding="utf-8") as file:
            file.write(textwrap.dedent("""
                import errno
                import os
                import socket

                try:
                    with socket.socket(socket.AF_INET6) as probe:
                        probe.bind(("::1", 0))
                except OSError as error:
                    assert error.errno in (errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT)
                else:
                    raise AssertionError("the loopback probe opened a port")
                assert os.environ["NO_ALBUMENTATIONS_UPDATE"] == "1"
            """))
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_refuses_connection_and_name_resolution_after_ipv6_probe(self):
        original = self.modality.read_text(encoding="utf-8")
        for event, operation in {
            "socket.connect": 'sys.audit("socket.connect", None, ("2001:db8::5", 443))',
            "socket.getaddrinfo": 'socket.getaddrinfo("192.0.2.5", 443, flags=socket.AI_NUMERICHOST)',
            "socket.bind": 'sys.audit("socket.bind", None, ("::", 0))',
        }.items():
            with self.subTest(event=event):
                self.modality.write_text(
                    original + "\nimport socket, sys\n" + operation + "\n", encoding="utf-8"
                )
                self.assert_refused(self.run_cli(), f"offline preparation blocked {event}")

    def test_ignores_inherited_launcher_overrides_and_refuses_existing_output(self):
        with patch.dict(os.environ, {"MAX_STEPS": "11", "NUM_GPUS": "4", "USE_WANDB": "1"}):
            result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.load("config.json")["training"]["max_steps"], 27)
        before = {path.name: path.read_bytes() for path in self.output.iterdir()}
        result = self.run_cli("--set", "MAX_STEPS=18")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("output already exists", result.stderr)
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()}, before)

    def input_directories(self):
        external = [self.root / f"Separate {name}" for name in ("dataset", "weights")]
        for directory in external:
            directory.mkdir()
            alias = self.upstream / directory.name.replace("Separate", "fixture")
            alias.symlink_to(directory, target_is_directory=True)
        return self.upstream, *external

    def test_refuses_export_inside_input_directories_or_symlink_aliases(self):
        for index, directory in enumerate(self.input_directories()):
            with self.subTest(directory=directory):
                alias = self.root / f"input-{index}"
                alias.symlink_to(directory, target_is_directory=True)
                nested = directory / "nested"
                nested.mkdir()
                for parent in (directory, alias / nested.name):
                    self.output = parent / "export"
                    self.assert_refused(self.run_cli(), "output is inside an input directory")

    def test_refuses_export_through_case_alias(self):
        _, dataset, _ = self.input_directories()
        alias = dataset.with_name(dataset.name.upper())
        if not alias.is_dir() or not alias.samefile(dataset):
            self.skipTest("requires a case-insensitive filesystem")
        self.output = alias / "export"
        self.assert_refused(self.run_cli(), "output is inside an input directory")

    def assert_refused(self, result, reason):
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(reason, result.stderr)
        self.assertFalse(self.output.exists())
