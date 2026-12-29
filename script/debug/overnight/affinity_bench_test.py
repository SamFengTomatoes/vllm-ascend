"""Exercise the benchmark wrapper and paired aggregation without network requests."""

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from affinity_report import compare


class Bench(unittest.TestCase):
    def test_legs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "warmup.json").write_text('{"prompt":"warm"}')
            for leg in ("A1", "B1", "B2", "A2"):
                path = Path(__file__).with_name("gap_bench.py")
                spec = importlib.util.spec_from_file_location("isolated_bench", path)
                bench = importlib.util.module_from_spec(spec)
                with patch.dict(
                    os.environ,
                    PORT="12345",
                    AFFINITY_LEG=leg,
                    AFFINITY_RESULTS=folder,
                    PREPARED=folder,
                    AFFINITY_PROFILE="0",
                ):
                    spec.loader.exec_module(bench)
                bench.validate = lambda _: [{"prompt": str(i), "sample": i} for i in range(16)]
                bench.requests = Mock()
                bench.requests.post.return_value.json.return_value = {
                    "success": True,
                    "usage": {"prompt_tokens": 8192, "completion_tokens": 8},
                }
                before = {
                    "num_requests_running": 0,
                    "num_requests_waiting": 0,
                    "prefix_cache_hits_total": 0,
                    "num_preemptions_total": 0,
                }
                after = dict(
                    before,
                    prompt_tokens_total=131072,
                    generation_tokens_total=16384,
                    spec_decode_num_draft_tokens_total=30,
                    spec_decode_num_accepted_tokens_total=18,
                )
                bench.metrics = Mock(side_effect=[before, before, before, after])

                def run(cmd, bench=bench, **kwargs):
                    self.assertEqual(cmd[:3], ["vllm", "bench", "serve"])
                    self.assertEqual(cmd[cmd.index("--max-concurrency") + 1], "8")
                    (bench.dest / "diagnostic.json").write_text(
                        json.dumps(
                            dict(
                                completed=16,
                                generated_texts=["a"] * 16,
                                input_lens=[8192] * 16,
                                output_lens=[1024] * 16,
                            )
                        )
                    )
                    return Mock(poll=lambda: 0, returncode=0)

                with patch.object(bench.subprocess, "Popen", run), contextlib.redirect_stdout(io.StringIO()):
                    bench.main()
                for name in ("before", "after"):
                    (root / f"{leg}.{name}.json").write_text(
                        json.dumps(dict(ok=True, expect="original" if leg[0] == "A" else "bound"))
                    )
                (root / f"{leg}.left").write_text("0")
                (root / f"{leg}.right").write_text("9")

            def sample(ms):
                from affinity_host import HOSTS

                return dict(
                    warnings=[], steady_steps=1, hosts={}, raw_ns={h: [{"iteration": [ms * 1000000]}] for h in HOSTS}
                )

            with patch("affinity_report.analyze", side_effect=[sample(v) for v in [5, 3, 4, 6]]):
                result = compare(root, root, root)
            self.assertEqual(result["pooled_A_minus_B_ms"]["core"]["iteration"]["median"], 2)
            self.assertEqual(result["legs"]["A1"]["acceptance"], 0.6)
