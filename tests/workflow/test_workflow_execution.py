"""Metadata-only tests: do not launch a candidate, Clawo, or Judge."""

import stat
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from goal.workflow.provisioning import execution


def info(mode, uid=40, gid=17, links=1):
    return SimpleNamespace(st_mode=mode, st_uid=uid, st_gid=gid, st_nlink=links)


class ExecutionReadinessTests(unittest.TestCase):
    def setUp(self):
        self.base = Path("/provisioned")
        self.roles = {name: execution.Role(uid, uid + 100, self.base / name)
                      for uid, name in enumerate(("candidate", "launch", "collector", "judge"), 101)}
        self.config = execution.Provisioning(operator_uid=40, launcher=self.base / "wrapper", **self.roles)
        self.files = {Path("/"): info(stat.S_IFDIR | 0o755, uid=0), self.base: info(stat.S_IFDIR | 0o755)}
        self.files.update({role.directory: info(stat.S_IFDIR | 0o700, role.uid, role.gid)
                           for role in self.roles.values()})
        self.files[self.config.launcher] = info(stat.S_IFREG | 0o750, gid=self.config.launch.gid)
        self.status = dict(Uid="102 102 102 102", Gid="202 202 202 202", Groups="202", CapInh="0",
                           CapPrm="0", CapEff="0", CapAmb="0", NoNewPrivs="0")
        self.start_patch(patch.object(execution.sys, "platform", "linux"))
        self.read = self.start_patch(patch.object(Path, "read_text", autospec=True, side_effect=self.read_status))
        self.lstat = self.start_patch(patch.object(Path, "lstat", autospec=True, side_effect=self.stat_path))

    def start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def stat_path(self, path):
        if path not in self.files:
            raise FileNotFoundError(str(path))
        return self.files[path]

    def read_status(self, path, *, encoding):
        self.assertEqual(path, Path("/proc/thread-self/status"))
        self.assertEqual(encoding, "ascii")
        return "\n".join(f"{key}:\t{value}" for key, value in self.status.items())

    def check(self, config=None, role="launch"):
        execution.check_readiness(self.config if config is None else config, process_role=role)

    def test_non_linux_rejects_before_inspection(self):
        with patch.object(execution.sys, "platform", "darwin"):
            with self.assertRaisesRegex(execution.ExecutionNotReady, "requires Linux"):
                execution.clawo_candidate_launcher(self.config)
        self.read.assert_not_called()
        self.lstat.assert_not_called()

    def test_roles_cannot_share_users_groups_or_operator_identity(self):
        for role in (replace(self.config.candidate, uid=self.config.judge.uid),
                     replace(self.config.candidate, gid=self.config.collector.gid),
                     replace(self.config.candidate, uid=self.config.operator_uid),
                     replace(self.config.candidate, uid=0), replace(self.config.candidate, gid=True)):
            with self.subTest(role=role), self.assertRaisesRegex(execution.ExecutionNotReady, "distinct non-root"):
                self.check(replace(self.config, candidate=role))
        with self.assertRaisesRegex(execution.ExecutionNotReady, "unknown execution role"):
            self.check(role="scheduler")
        with self.assertRaisesRegex(execution.ExecutionNotReady, "provisioning is required"):
            self.check({"launcher": str(self.config.launcher)})
        self.read.assert_not_called()

    def test_process_identity_groups_and_capabilities_must_match(self):
        for key, value in (("Uid", "102 102 103 102"), ("Gid", "202 202 202 203"),
                           ("Groups", "202 204"), ("CapEff", "1"), ("CapPrm", "1"),
                           ("CapAmb", "1"), ("CapInh", "1"), ("CapEff", "")):
            with self.subTest(key=key, value=value), patch.dict(self.status, {key: value}):
                with self.assertRaisesRegex(execution.ExecutionNotReady, f"{key}|supplementary groups"):
                    self.check()
        self.lstat.assert_not_called()

    def test_candidate_identity_requires_no_new_privileges(self):
        candidate = {"Uid": "101 101 101 101", "Gid": "201 201 201 201", "Groups": ""}
        with patch.dict(self.status, candidate):
            with self.assertRaisesRegex(execution.ExecutionNotReady, "requires no_new_privs"):
                self.check(role="candidate")
            with self.assertRaisesRegex(execution.ExecutionNotReady, "Uid does not match"):
                execution.clawo_candidate_launcher(self.config)

    def test_role_directory_must_be_private_and_role_owned(self):
        judge = self.config.judge
        for metadata in (info(stat.S_IFDIR | 0o770, judge.uid, judge.gid),
                         info(stat.S_IFDIR | 0o700, self.config.candidate.uid, judge.gid),
                         info(stat.S_IFDIR | 0o700, judge.uid, self.config.candidate.gid),
                         info(stat.S_IFLNK | 0o700, judge.uid, judge.gid)):
            with self.subTest(metadata=metadata), patch.dict(self.files, {judge.directory: metadata}):
                with self.assertRaisesRegex(execution.ExecutionNotReady, "judge role directory"):
                    self.check()

    def test_paths_cannot_be_relative_nested_or_under_unsafe_ancestors(self):
        for path in (Path("judge"), self.base / ".." / "judge", Path("//")):
            with self.subTest(path=path), self.assertRaisesRegex(execution.ExecutionNotReady, "canonical"):
                self.check(replace(self.config, judge=replace(self.config.judge, directory=path)))
        nested = self.config.candidate.directory / "judge"
        with self.assertRaisesRegex(execution.ExecutionNotReady, "unprotected provisioned ancestor"):
            self.check(replace(self.config, judge=replace(self.config.judge, directory=nested)))
        for metadata in (info(stat.S_IFLNK | 0o755), info(stat.S_IFDIR | 0o775),
                         info(stat.S_IFDIR | 0o755, uid=self.config.candidate.uid)):
            with self.subTest(metadata=metadata), patch.dict(self.files, {self.base: metadata}):
                with self.assertRaisesRegex(execution.ExecutionNotReady, "unprotected provisioned ancestor"):
                    self.check()

    def test_launcher_must_be_operator_owned_and_restricted(self):
        gid = self.config.launch.gid
        for metadata in (info(stat.S_IFREG | 0o755, gid=gid), info(stat.S_IFREG | 0o770, gid=gid),
                         info(stat.S_IFREG | 0o4750, gid=gid), info(stat.S_IFREG | 0o750, uid=102, gid=gid),
                         info(stat.S_IFREG | 0o750, gid=201), info(stat.S_IFLNK | 0o750, gid=gid),
                         info(stat.S_IFREG | 0o750, gid=gid, links=2)):
            with self.subTest(metadata=metadata), patch.dict(self.files, {self.config.launcher: metadata}):
                with self.assertRaisesRegex(execution.ExecutionNotReady, "operator-owned executable"):
                    execution.clawo_candidate_launcher(self.config)

    def test_launch_checks_digest_for_restricted_launcher(self):
        with patch.object(execution, "sha256_file", return_value="1" * 64):
            self.check(replace(self.config, launcher_sha256="1" * 64))
            with self.assertRaisesRegex(execution.ExecutionNotReady, "launcher digest changed"):
                self.check(replace(self.config, launcher_sha256="2" * 64))

    def test_missing_provisioning_metadata_is_blocked(self):
        del self.files[self.config.collector.directory]
        with self.assertRaisesRegex(execution.ExecutionNotReady, "cannot inspect execution boundary"):
            self.check()
        self.read.side_effect = PermissionError("status unavailable")
        with self.assertRaisesRegex(execution.ExecutionNotReady, "status unavailable"):
            self.check()

    def test_candidate_goal_fragment_contains_only_fixed_launcher_prefix(self):
        self.assertEqual(execution.clawo_candidate_launcher(self.config), {"launcher": [str(self.config.launcher)]})
        self.read.assert_called_once_with(Path("/proc/thread-self/status"), encoding="ascii")
