"""CPU tests for reading native launcher defaults and producing reviewable plans."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_config import differences, launcher_config, parse_config, plans, trainer_seed


class ConfigTests(unittest.TestCase):
    script = '''
export GB0_BATCH_SIZE="\x24{GB0_BATCH_SIZE:-20}" # batch per rank
export GB0_AC_N=26
exec "$GB0_PYTHON" scripts/train.py --config "configs.example.config"
'''

    def test_reads_defaults_and_respects_shell_precedence(self):
        name, settings = launcher_config(self.script, {})
        self.assertEqual(name, "example")
        self.assertEqual(settings, {"GB0_BATCH_SIZE": "20", "GB0_AC_N": "26"})
        _, settings = launcher_config(self.script, {"GB0_BATCH_SIZE": "8", "GB0_AC_N": "4"})
        self.assertEqual(settings, {"GB0_BATCH_SIZE": "8", "GB0_AC_N": "26"})
        source = '''
import os
size = int(os.environ.get("GB0_BATCH_SIZE", "4"))
config = dict(batch=size, optimizers=dict(betas=(0.88, 0.995)))
'''
        self.assertEqual(parse_config(source, settings)["batch"], 8)
        self.assertEqual(parse_config(source, {})["batch"], 4)
        self.assertEqual(parse_config(source, {})["optimizers"]["betas"], ["__tuple__", 0.88, 0.995])
        self.assertEqual(trainer_seed("class Trainer:\n def __init__(self, seed: int = 73): pass"), 73)

    def test_rejects_unresolved_or_ambiguous_sources(self):
        for script in [self.script * 2, self.script.replace("=26", "=$(id)"),
                       self.script.strip() + " --batch-size 11", "echo missing"]:
            with self.assertRaises(ValueError):
                launcher_config(script, {})
        with self.assertRaises(ValueError):
            parse_config("config = __import__('os').system('false')", {})

    def test_conditional_or_unexported_settings_are_not_reported_as_effective(self):
        for script in ("if false; then\n" + self.script + "\nfi",
                       self.script.replace("export GB0_AC_N", "GB0_AC_N"),
                       self.script.replace("exec ", "unset GB0_BATCH_SIZE\nexec ")):
            with self.subTest(script=script), self.assertRaises(ValueError):
                launcher_config(script, {})

    def test_explicit_world_size_is_consistent_after_resizing(self):
        config = {"launch": {"gpu_ids": [2, 3], "world_size": 2, "num_processes": 2},
                  "train": {"max_steps": 3, "world_size": 2},
                  "dataloaders": {"train": {"transform": {"image_cfg": {}}}}}
        for variant in plans(config, world=1).values():
            self.assertEqual(variant["launch"], {"gpu_ids": [0], "world_size": 1, "num_processes": 1})
            self.assertEqual(variant["train"]["world_size"], 1)
        self.assertEqual(config["train"]["world_size"], 2)
        config["launch"]["world_size"] = 5
        with self.assertRaisesRegex(ValueError, "world_size"):
            plans(config, world=1)

    def test_short_window_preserves_schedule_and_performance_loader(self):
        config = {"launch": {"gpu_ids": [0]}, "train": {"max_steps": 300, "checkpoint_interval": 500},
                  "schedulers": {"warmup_steps": 10, "decay_steps": 300},
                  "dataloaders": {"train": {"batch_size_per_gpu": 20, "num_workers": 8,
                      "persistent_workers": True, "transform": {"image_cfg": {"enable_image_aug": True}}}}}
        native = plans(config)
        self.assertEqual(native["performance"], config)
        planned = plans(config, steps=4, batch=2, world=2)
        for item in planned.values():
            self.assertEqual(item["schedulers"], config["schedulers"])
            self.assertEqual(item["launch"]["gpu_ids"], [0, 1])
            self.assertEqual(item["dataloaders"]["train"]["batch_size_per_gpu"], 2)
        self.assertEqual(planned["performance"]["dataloaders"]["train"]["num_workers"], 8)
        self.assertFalse(planned["precision"]["dataloaders"]["train"]["transform"]["image_cfg"]["enable_image_aug"])
        self.assertEqual(config["train"]["max_steps"], 300)
        changed = {row["field"] for row in differences(config, planned["precision"])}
        self.assertIn("dataloaders.train.batch_size_per_gpu", changed)
        self.assertIn("launch.gpu_ids", changed)
        self.assertNotIn("schedulers.decay_steps", changed)
        with self.assertRaises(ValueError):
            plans(config, steps=301)
