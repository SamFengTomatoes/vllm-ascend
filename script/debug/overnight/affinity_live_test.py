"""仅使用合成的 procfs、容器标识和模拟的 Linux 调度调用。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import affinity_live as a


class Test(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.state = self.root / "round.json"
        self.cid = "d" * 64
        self.cg = f"0::/system.slice/docker-{self.cid}.scope\n"
        self.masks = {}
        self.writes = []
        self.ids = [100, 200, 300, 400, 500]
        self.groups = ["0,2", "4-7", "8-11", "12-15", "16-19"]
        self.watcher = None
        for p in [
            patch.object(a, "PROC", self.root),
            patch.object(a.subprocess, "check_output", return_value=self.cid + " true 10"),
            patch.object(a.os, "sched_getaffinity", lambda tid: set(self.masks[tid]), create=True),
            patch.object(a.os, "sched_setaffinity", self.set_mask, create=True),
        ]:
            p.start()
            self.addCleanup(p.stop)
        boot = self.root / "sys/kernel/random/boot_id"
        boot.parent.mkdir(parents=True)
        boot.write_text("machine")
        self.make(self.root / "10", 10, 1)
        self.masks[10] = set(range(20))
        self.masks[999] = {1}
        for i, pid in enumerate(self.ids):
            folder = self.root / str(pid)
            self.make(folder, pid, 10 + i)
            title = "EngineCore" if i == 0 else f"Worker_TP{i - 1}_EP{i - 1}"
            (folder / "cmdline").write_bytes(("VLLM::" + title + "\0").encode())
            self.thread(pid, pid, 10 + i, range(20))
            self.thread(pid, pid + 1, 20 + i, [1, 4, 6])
        self.before = dict(self.masks)

    def make(self, folder, tid, started):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "stat").write_text(f"{tid} (thread ) with spaces) S " + "0 " * 18 + str(started) + " 0")
        (folder / "cgroup").write_text(self.cg)

    def thread(self, pid, tid, started, mask):
        path = self.root / str(pid) / "task" / str(tid)
        self.make(path, tid, started)
        (path / "status").write_text(f"Name: x\nTgid:\t{pid}\n")
        self.masks[tid] = set(mask)

    def set_mask(self, tid, mask):
        self.writes.append(tid)
        self.masks[tid] = set(mask)
        if self.watcher:
            self.watcher(tid)

    def call(self, action, expect="bound"):
        return a.execute(
            NS(
                action=action,
                state=self.state,
                pids=self.ids,
                container="test",
                cpus=self.groups,
                expect=expect,
            )
        )

    def test_rounds(self):
        self.assertTrue(self.call("snapshot")["ok"])
        self.assertEqual(self.writes, [])
        with self.assertRaises(FileExistsError):
            self.call("snapshot")
        for _ in range(2):
            self.assertTrue(self.call("apply")["ok"])
            self.assertTrue(self.call("verify")["ok"])
            for i, pid in enumerate(self.ids):
                for tid in (pid, pid + 1):
                    self.assertEqual(self.masks[tid], a.cpus(self.groups[i]))
            self.assertTrue(self.call("restore")["ok"])
            self.assertEqual(self.masks, self.before)
            self.assertTrue(self.call("verify", "original")["ok"])
        self.assertNotIn(999, self.writes)
        self.assertNotIn(10, self.writes)

    def test_hot(self):
        self.call("snapshot")
        self.thread(100, 102, 88, [2, 5])

        def spawn(_):
            self.watcher = None
            self.thread(100, 103, 95, [4, 9])

        self.watcher = spawn
        self.assertTrue(self.call("apply")["ok"])
        self.assertEqual(self.masks[103], {0, 2})
        self.thread(100, 101, 116, [0, 2])
        self.thread(200, 202, 121, [4, 5, 6, 7])
        res = self.call("restore")
        self.assertTrue(res["ok"])
        self.assertEqual(res["roles"]["core"]["hot"], 2)
        self.assertEqual(self.masks[101], self.before[100])
        self.assertEqual(self.masks[102], {2, 5})
        self.assertEqual(self.masks[103], self.before[100])
        self.assertEqual(self.masks[202], self.before[200])

    def test_clip(self):
        self.call("snapshot")

        def clip(tid):
            self.watcher = None
            self.masks[tid] = {2}

        self.watcher = clip
        result = self.call("apply")
        self.assertFalse(result["ok"])
        self.assertTrue(result["rollback"]["ok"])
        self.assertEqual(self.masks, self.before)

    def test_interrupt(self):
        self.call("snapshot")

        def fail(_):
            if len(self.writes) == 4:
                raise KeyboardInterrupt

        self.watcher = fail
        self.assertTrue(self.call("apply")["rollback"]["ok"])
        self.assertEqual(self.before, self.masks)

    def test_one_thread_denied(self):
        self.call("snapshot")
        self.call("apply")

        def denied(tid, mask):
            if tid == 100:
                raise PermissionError("mock failure")
            self.set_mask(tid, mask)

        with patch.object(a.os, "sched_setaffinity", denied):
            report = self.call("restore")
        self.assertFalse(report["ok"])
        self.assertEqual(report["roles"]["core"]["bad_tids"], [100])
        self.assertEqual(self.masks[101], self.before[101])
        self.assertTrue(self.call("restore")["ok"])
        self.assertEqual(self.masks, self.before)

    def test_pid_cycle(self):
        self.call("snapshot")
        self.make(self.root / "200", 200, 800)
        with self.assertRaises(ValueError):
            self.call("apply")
        self.assertEqual(self.writes, [])

    def test_foreign(self):
        self.call("snapshot")
        (self.root / "300/task/301/cgroup").write_text("0::/docker/foreign\n")
        with self.assertRaises(ValueError):
            self.call("apply")
        self.assertFalse(self.writes)

    def test_recover_surviving_roles(self):
        self.call("snapshot")
        self.call("apply")
        self.make(self.root / "100", 100, 700)
        self.writes.clear()
        self.assertFalse(self.call("restore")["ok"])
        self.assertEqual(json.loads(self.state.read_text())["mode"], "restore_incomplete")
        self.assertEqual(set(self.writes), {200, 201, 300, 301, 400, 401, 500, 501})

    def test_bad_title(self):
        (self.root / "200/cmdline").write_bytes(b"VLLM::Worker_TP01")
        with self.assertRaises(ValueError):
            self.call("snapshot")

    def test_overlapping(self):
        self.groups[-1] = "2-3"
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.call("snapshot")
        self.assertFalse(self.writes)

    def test_cpu_ids(self):
        for bad in ("-1", "0,", "1,1", "3-2", "1x", "8-10,10-11"):
            with self.assertRaises(ValueError):
                a.cpus(bad)
        self.groups[-1] = "22"
        with self.assertRaises(ValueError):
            self.call("snapshot")


if __name__ == "__main__":
    unittest.main()
