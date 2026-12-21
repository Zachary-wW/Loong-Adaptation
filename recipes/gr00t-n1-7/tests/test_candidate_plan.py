import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


CHECKER = Path(__file__).resolve().parents[1] / "check_candidate_plan.py"


class CandidatePlanTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="candidate checkout ")
        self.addCleanup(temp.cleanup)
        checkout = Path(temp.name)
        self.other_checkout = checkout / "other checkout"
        self.entry = checkout / "loongforge/train.py"
        self.entry.parent.mkdir()
        self.entry.touch()
        self.config = checkout / "configs/models/gr00t_n1_7/gr00t_n1_7.yaml"
        self.config.parent.mkdir(parents=True)
        self.config.write_text("model: {}\n")
        self.plan = {
            "argv": [
                "/local/python", str(self.entry), "--model-name", "gr00t_n1_7",
                "--config-file", str(self.config),
                "--train-iters", "30", "--lr-decay-iters", "10000", "--lr-warmup-iters", "500",
                "--lr-decay-style", "cosine", "--seed", "42", "--per-device-batch-size", "32",
                "--gradient-accumulation-steps", "1", "--dtype", "bfloat16",
                "--optimizer", "AdamW", "--weight-decay-grouping", "bias_norm",
                "--training-phase", "sft", "--dataset-strategy", "gr00t_n1_7",
                "--dataset-format", "lerobot_datasets", "--video-backend", "torchcodec",
                "--num-workers", "4", "--dataloader-multiprocessing-context", "fork",
                "--distributed-strategy", "ddp", "--lr-base", "1e-4", "--weight-decay", "1e-5",
                "--adam-beta1", "0.9", "--adam-beta2", "0.999", "--adam-eps", "1e-8",
                "--clip-grad", "1.0", "--pretrained-checkpoint", "/assets/model weights",
                "--dataset-path=/assets/episodes", "--output-dir", "/local/run output",
                "--save-interval", "1000", "--log-interval", "1", "model.strict_determinism=true",
            ],
            "env": {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        }

    def check(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(CHECKER), *args],
            input=json.dumps(self.plan), text=True, capture_output=True, timeout=10,
        )

    def test_strict_and_default_have_distinct_stop_and_schedule(self):
        checked = self.check()
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(json.loads(checked.stdout), {
            "mode": "strict", "stop_step": 30, "schedule_steps": 10000, "warmup_steps": 500,
        })
        self.plan["argv"].remove("model.strict_determinism=true")
        self.plan["argv"][self.plan["argv"].index("--train-iters") + 1] = "10000"
        self.plan["env"].clear()
        self.assertEqual(self.check("--default").returncode, 0)

    def test_rejects_using_short_window_as_schedule(self):
        self.plan["argv"][self.plan["argv"].index("--lr-decay-iters") + 1] = "30"
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("--lr-decay-iters", checked.stderr)

    def test_rejects_shadowing_stop_and_missing_strict_env(self):
        self.plan["argv"].append("--train-iters=10000")
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("--train-iters", checked.stderr)
        self.plan["argv"].pop()
        self.plan["env"].clear()
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("CUBLAS_WORKSPACE_CONFIG", checked.stderr)


    def test_rejects_changed_comparison_settings(self):
        for flag, wrong in (
            ("--seed", "21"), ("--per-device-batch-size", "16"),
            ("--gradient-accumulation-steps", "2"), ("--dtype", "float32"),
            ("--optimizer", "SGD"), ("--weight-decay-grouping", "all"),
        ):
            with self.subTest(flag=flag):
                argv = self.plan["argv"]
                index = argv.index(flag) + 1
                argv[index], original = wrong, argv[index]
                checked = self.check()
                argv[index] = original
                self.assertEqual(checked.returncode, 2)
                self.assertIn(flag, checked.stderr)

    def test_assets_must_be_bound_once(self):
        argv = self.plan["argv"]
        argv.append("--pretrained-checkpoint=/another/checkpoint")
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("--pretrained-checkpoint", checked.stderr)
        argv.pop()
        argv.remove("--dataset-path=/assets/episodes")
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("--dataset-path", checked.stderr)
        argv.extend(("--dataset-path", ""))
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("--dataset-path", checked.stderr)

    def test_config_must_be_bound_once(self):
        argv = self.plan["argv"]
        index = argv.index("--config-file")
        argv.append(f"--config-file={self.config}")
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("--config-file", checked.stderr)
        del argv[index:index + 2]
        checked = self.check()
        self.assertEqual(checked.returncode, 0, checked.stderr)
        argv.pop()
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("--config-file", checked.stderr)

    def test_output_save_and_log_flags_must_be_bound_once(self):
        argv = self.plan["argv"]
        for flag, wrong in (("--output-dir", "/local/other"), ("--save-interval", "2000"), ("--log-interval", "2")):
            with self.subTest(flag=flag):
                index = argv.index(flag)
                original = argv[index:index + 2]
                argv.append(f"{flag}={original[1]}")
                checks = [self.check()]
                argv.pop()
                del argv[index:index + 2]
                checks.append(self.check())
                replacement = "" if flag == "--output-dir" else wrong
                argv.insert(index, f"{flag}={replacement}")
                checks.append(self.check())
                argv[index:index + 1] = original
                for checked in checks:
                    self.assertEqual(checked.returncode, 2, checked.stderr)
                    self.assertIn(flag, checked.stderr)

    def test_config_must_be_candidate_yaml_in_entry_checkout(self):
        other_config = self.other_checkout / "configs/models/gr00t_n1_7/gr00t_n1_7.yaml"
        other_config.parent.mkdir(parents=True)
        wrong_config = self.config.with_name("other.yaml")
        argv = self.plan["argv"]
        index = argv.index("--config-file") + 1
        for wrong in (other_config, wrong_config):
            with self.subTest(config=wrong):
                wrong.write_text(self.config.read_text())
                argv[index] = str(wrong)
                checked = self.check()
                self.assertEqual(checked.returncode, 2)
                self.assertIn("--config-file", checked.stderr)

    def test_training_entry_must_exist(self):
        self.entry.unlink()
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("loongforge/train.py", checked.stderr)

    def test_rejects_overrides_of_frozen_model_and_data_settings(self):
        argv = self.plan["argv"]
        for override in (
            "model.state_dropout_prob=0", "data.shuffle=false", "data.relative_stats_path",
            "model={state_dropout_prob: 0}", "data[shuffle]=false",
            "model.strict_determinism=true",
        ):
            with self.subTest(override=override):
                argv.append(override)
                checked = self.check()
                argv.pop()
                self.assertEqual(checked.returncode, 2, checked.stderr)
                self.assertIn(override.partition("=")[0], checked.stderr)

    def test_accepts_existing_operator_path_overrides_once(self):
        root = self.entry.parents[1]
        (root / "gr00t").mkdir()
        modality = root / "modality.py"
        modality.touch()
        stats = root / "relative.json"
        stats.write_text("{}")
        argv = self.plan["argv"]
        argv.extend((
            f"data.relative_stats_path={stats}", f"data.modality_config_path={modality}",
            f"data.native_gr00t_root={root}", f"data.cosmos_processor_path={root}",
            f"model.model_name={root}",
        ))
        checked = self.check()
        self.assertEqual(checked.returncode, 0, checked.stderr)
        argv.append(f"data.relative_stats_path={stats}")
        checked = self.check()
        self.assertEqual(checked.returncode, 2, checked.stderr)
        self.assertIn("data.relative_stats_path", checked.stderr)

    def test_rejects_unusable_operator_path_overrides(self):
        root = self.entry.parents[1]
        argv = self.plan["argv"]
        for key, value in (
            ("data.relative_stats_path", str(root / "missing.json")),
            ("data.relative_stats_path", str(root)),
            ("data.relative_stats_path", ""),
            ("data.relative_stats_path", "${oc.env:RELATIVE_STATS}"),
            ("data.native_gr00t_root", str(root)),
            ("data.cosmos_processor_path", str(self.config)),
            ("model.model_name", "nvidia/Cosmos-Reason2-2B"),
        ):
            with self.subTest(key=key, value=value):
                argv.append(f"{key}={value}")
                checked = self.check()
                argv.pop()
                self.assertEqual(checked.returncode, 2, checked.stderr)
                self.assertIn(key, checked.stderr)


    def test_rejects_hidden_native_root(self):
        self.plan["env"]["GROOT_NATIVE_ROOT"] = "/unreviewed"
        checked = self.check()
        self.assertEqual(checked.returncode, 2)
        self.assertIn("data.native_gr00t_root", checked.stderr)

    def test_effective_check_rejects_modified_yaml_before_launching_parser(self):
        self.config.write_text("model: {state_dropout_prob: 0}\n")
        checked = self.check("--effective")
        self.assertEqual(checked.returncode, 2)
        self.assertIn("YAML differs", checked.stderr)

    def test_effective_check_binds_configured_assets_and_frozen_settings(self):
        module = runpy.run_path(str(CHECKER))
        check_effective = module["check_effective_config"]
        _, bindings = module["check_plan"](self.plan, default=False)
        settings = {name: section.copy() for name, section in bindings.items()}
        frozen = {"training": {"lr_warmup_iters": 500}, "model": {"use_flash_attention": True},
                  "data": {"shuffle": True}}
        for name, fields in frozen.items():
            settings[name].update(fields)
        digest = module["config_digest"](frozen)
        with patch.dict(check_effective.__globals__, EFFECTIVE_SHA256=digest):
            self.assertEqual(check_effective(settings, bindings), digest)
            settings["training"]["lr_warmup_iters"] = 0
            with self.assertRaisesRegex(ValueError, "effective GR00T replay settings changed"):
                check_effective(settings, bindings)
            settings["training"]["lr_warmup_iters"] = 500
            settings["data"]["native_gr00t_root"] = "/unreviewed"
            with self.assertRaisesRegex(ValueError, "effective data.native_gr00t_root"):
                check_effective(settings, bindings)
