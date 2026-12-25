# SPDX-License-Identifier: Apache-2.0
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script/debug"))
import record_8k as ledger  # noqa: E402


def test_history(tmp_path):
    out = tmp_path / "history"
    run = tmp_path / "novel-dev.ABC123"
    run.mkdir()
    ledger.update(out, [ledger.load_run(run)])
    assert "INCOMPLETE" in (out / "PERFORMANCE.md").read_text()
    (run / "launch").write_text(
        'vllm serve /model --additional-config {"openpangu_fuse_sink":true,"openpangu_pack_block_tables":true} '
        "--tensor-parallel-size 4"
    )
    (run / "command.json").write_text(
        json.dumps(
            [
                "--num-prompts",
                "16",
                "--custom-output-len",
                "8192",
                "--max-concurrency",
                "8",
                "--request-rate",
                "inf",
            ]
        )
    )
    (run / "responses.jsonl").write_text('{"success":true}\n' * 16)
    (run / "manifest.json").write_text(json.dumps(dict(dataset_sha256="e" * 64)))
    (run / "summary.json").write_text(
        json.dumps(
            dict(verdict="FAIL", requests=16, peak=8, counters_match=True, server_tokens=[131072] * 2, mean_tpot_ms=30)
        )
    )
    (run / "versions").write_text("\n".join(k * 40 for k in "abc"))
    (run / "experiment.txt").write_text("备注|文字")
    row = ledger.load_run(run)
    ledger.update(out, [row])
    ledger.update(out, [row])
    with (out / "PERFORMANCE.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["状态"] == "FAIL" and rows[0]["Ascend 推理"] == "c" * 40
    assert rows[0]["满批块表合并配置"] == "开"
    assert "满批块表合并配置" in (out / "PERFORMANCE.md").read_text()
    assert r"备注\|文字" in (out / "PERFORMANCE.md").read_text()
    with pytest.raises(ValueError):
        ledger.update(out, [dict(row, dataset="bad")])
    (run / "responses.jsonl").write_text('{"success":true}\n')
    assert ledger.load_run(run)["summary"]["verdict"] == "INVALID"


def test_bad_run(tmp_path):
    with pytest.raises(ValueError):
        ledger.load_run(tmp_path / "unrelated")
