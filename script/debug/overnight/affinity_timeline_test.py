"""Synthetic TP4 timelines. No Docker or NPU access."""

import csv
import tempfile
import unittest
from pathlib import Path

import affinity_device as device
import affinity_host as host
from gap_host import RECORD


class Timeline(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def markers(self):
        for rank in range(-1, 4):
            events = [
                ("worker.enter", rank),
                ("prep.begin", 32),
                ("inputs.begin", 0),
                ("fill.begin", 0),
                ("index.end", 0),
                ("inputs.end", 0),
                ("metadata.begin", 8),
                ("metadata.end", 0),
                ("clamp.begin", 0),
                ("replay.begin", 0),
                ("replay.end", 0),
                ("replay.begin", 0),
                ("replay.end", 0),
                ("event.wait.begin", 0),
                ("event.wait.end", 0),
                ("worker.take.end", 0),
            ]
            if rank < 0:
                events = [("schedule.begin", 0), ("schedule.end", 32), ("take.end", 0)]
            with (self.root / f"gap-{rank}.bin").open("wb") as out:
                for step in (1, 2, 3, 4):
                    for offset, (key, val) in enumerate(events):
                        t = 100 * step + (rank + 1) * 3 + offset
                        out.write(RECORD.pack(t + 50, t, val, key.encode()))
                out.write(bytes(RECORD.size))

    def test_windows(self):
        self.markers()
        data = host.analyze(self.root, 0, 500)
        self.assertEqual(data["steady_steps"], 2)
        self.assertEqual(data["warnings"], [])
        self.assertEqual(data["raw_ns"]["rank0"][0]["index.end->clamp.begin"], [4])
        self.assertEqual(data["raw_ns"]["core"][0]["iteration"], [100])
        self.assertEqual(host.analyze(self.root, 0, 450)["steady_steps"], 1)
        (self.root / "gap-3.bin").unlink()
        self.assertEqual(host.analyze(self.root, 0, 500)["steady_steps"], 0)

    def test_device(self):
        paths = []
        events = [(op, "1", "") for _ in range(92) for op in (device.PRE, device.AR)]
        events.extend([("GreaterEqual", "2", "32")] * 3 + [(device.AR, "2", "")] * 9)
        events.extend(
            [
                ("Pack", "2", "8,3"),
                ("Fill", "0", "1"),
                ("Index", "0", "24"),
                ("ClipByValueV2", "0", "32"),
                ("GreaterEqual", "1", "32"),
                (device.AR, "1", ""),
                (device.PRE, "1", ""),
            ]
        )
        for rank in range(4):
            path = self.root / f"tp{rank}_rank{rank}_test" / "kernel_details.csv"
            path.parent.mkdir()
            paths.append(path)
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Type", "Model ID", "Input Shapes", "Output Shapes", "Start Time(us)", "Duration(us)"])
                for i, (op, model, out) in enumerate(events):
                    writer.writerow(
                        [
                            op,
                            model,
                            "32,4,2560;" if op == device.PRE else "",
                            out,
                            f"{1798097178744398 + 10 * i}.00{rank}",
                            "2",
                        ]
                    )
        report = device.report(paths)
        self.assertEqual(report["counts"]["paired_steps"], 1)
        self.assertEqual(report["ranks"][0]["steps"][0]["ms"]["pack_fill"], 0.008)
        with self.assertRaises(ValueError):
            device.report(paths[:-1] + paths[:1])

    def test_overlap(self):
        rows = [device.Event(i, j, "x", "1", "", False) for i, j in ((0, 10), (5, 14), (16, 40))]
        self.assertEqual(device.uncovered(rows, 3, 20), 2)
        with self.assertRaises(ValueError):
            device.ns("1.0001")
