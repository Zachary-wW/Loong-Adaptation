import argparse
import io
import json
import os
import unittest
from unittest.mock import patch

from task import resources


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(gpus=1, samples=2, interval=1, min_free_memory_mib=None,
                                       peak_mib=8000, margin_mib=500)
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        sleep = patch.object(resources.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def probe(self, replies):
        with patch.object(resources, "query", side_effect=replies):
            return resources.discover(self.args)

    def test_busy_process_utilization_memory_and_uuid_drift(self):
        first = ("1,GPU-a,20,49000,50000,0\n2,GPU-b,80,48000,50000,1\n"
                 "3,GPU-c,0,9500,10000,0\n4,GPU-d,0,18000,20000,0\n"
                 "5,GPU-e,0,8499,9000,0")
        last = first.replace("GPU-d", "GPU-other").replace("9500", "8700")
        result = self.probe([first, "GPU-a,123", last, ""])
        self.assertEqual(result["devices"], [3])
        self.assertEqual(result["min_free_memory_mib"], 8500)
        self.assertEqual(result["observed_free_mib"], [8700])
        self.args.gpus = 2
        self.assertEqual(self.probe([first, "GPU-a,123", last, ""])["status"], "unavailable")

    def test_missing_floor_ignores_masked_devices_and_never_asserts_fit(self):
        self.args.peak_mib = None
        self.args.margin_mib = 0
        rows = "0,GPU-x,0,12000,13000,0\n7,GPU-y,0,9000,10000,0"
        os.environ["CUDA_VISIBLE_DEVICES"] = "7"
        result = self.probe([rows, ""] * 2)
        self.assertEqual(result["status"], "idle_only")
        self.assertEqual(result["devices"], [7])
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self.assertEqual(self.probe([rows, ""])["status"], "unavailable")

    def test_malformed_probes_fail_closed(self):
        row = "2,GPU-a,0,49000,50000,0"
        for rows, apps in [(row, "GPU-b,2"), (row, "bad"), (row + "\n" + row, ""),
                           (row.replace("49000", "N/A"), ""), ("", "")]:
            self.assertEqual(self.probe([rows, apps])["status"], "unavailable")

    def test_cli_observes_only_visible_devices_in_execution_environment(self):
        first = ("5,GPU-z,0,13500,16000,0\n3,GPU-w,0,14000,16000,0\n"
                 "1,GPU-l,0,30000,32000,0")
        last = first.replace("14000", "12000")
        os.environ["CUDA_VISIBLE_DEVICES"] = "3,GPU-z"
        with patch.object(resources, "query", side_effect=[first, "", last, ""]) as query, \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            code = resources.main(["--gpus", "2", "--samples", "2", "--min-free-memory-mib", "9000"])
        self.assertEqual(code, 0)
        self.assertEqual([call.args[0][0] for call in query.call_args_list], ["nvidia-smi"] * 4)
        result = json.loads(stdout.getvalue())
        self.assertEqual(resources.validate_allocation(result), ([5, 3], ["GPU-z", "GPU-w"], 9000))
        self.assertEqual(result["observed_free_mib"], [13500, 12000])

    def test_failed_second_probe_invalidates_first_observation(self):
        result = self.probe(["0,GPU-x,0,9000,10000,0", "", FileNotFoundError()])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["probe_errors"], 1)
        self.assertNotIn("devices", result)

    def test_removed_cluster_options_never_fall_back_to_local_devices(self):
        with patch.object(resources, "query") as query, patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as error:
                resources.main(["--gpus", "1", "--namespace", "old", "--selector", "role=train"])
        self.assertEqual(error.exception.code, 2)
        query.assert_not_called()
