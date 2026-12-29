"""Exercise the host driver with harmless stand-ins for Docker and affinity calls."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class Driver(unittest.TestCase):
    def test_success_and_interrupt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, body in {
                "docker": "echo " + "1" * 64,
                "flock": "exit 0",
                "python3": 'echo "$3 ${7:-}" >> "$HOME/calls"',
                "client": 'echo "$AFFINITY_LEG" >> "$HOME/legs"; test "$AFFINITY_LEG" != "$FAIL"',
            }.items():
                p = root / name
                p.write_text("#!/bin/bash\n" + body + "\n")
                p.chmod(0o700)
            for fail in ("", "B1"):
                out = root / ("run" + fail)
                cmd = [
                    "bash",
                    str(Path(__file__).with_name("affinity_ab.sh")),
                    str(out),
                    "offline",
                    "10",
                    "11",
                    "12",
                    "13",
                    "14",
                    "0",
                    "1",
                    "2",
                    "3",
                    "4",
                    "--",
                    "client",
                ]
                result = subprocess.run(
                    cmd,
                    env=dict(os.environ, HOME=folder, PATH=folder + ":" + os.environ["PATH"], FAIL=fail),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode == 0, not fail, result.stderr)
                self.assertEqual(
                    (root / "legs").read_text().split(), ["A1", "B1"] if fail else ["A1", "B1", "B2", "A2"]
                )
                calls = [s.split()[0] for s in (root / "calls").read_text().splitlines()]
                self.assertEqual(calls.count("apply"), 1)
                self.assertEqual(calls.count("restore"), 1)
                self.assertEqual(calls[-1], "verify")
                for name in ("calls", "legs"):
                    (root / name).unlink()
