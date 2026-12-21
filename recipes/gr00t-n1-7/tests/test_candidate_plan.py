import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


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
                "--dataset-path=/assets/episodes", "model.strict_determinism=true",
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
