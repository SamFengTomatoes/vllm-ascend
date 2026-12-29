# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import json
import shlex
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[3] / "script/serve/openpangu.sh"
FLAGS = {
    "OMNI_FIA": "openpangu_omni_fia",
    "SHARE_FIA_TILING": "openpangu_share_fia_tiling",
    "OMNI_PREFILL_FIA": "openpangu_omni_prefill_fia",
    "OMNI_MHC": "openpangu_omni_mhc",
    "SHARE_PREFILL_ROPE": "openpangu_share_prefill_rope",
    "BATCH_DECODE_ROPE": "openpangu_batch_decode_rope",
}


def preview(**options):
    # No external tools (including docker) are reachable in preview mode.
    return subprocess.run(
        ["/bin/bash", str(LAUNCHER), "config"],
        env={"PATH": "/nonexistent", **options},
        text=True,
        capture_output=True,
    )


@pytest.mark.parametrize("bits", list(itertools.product("01", repeat=len(FLAGS))))
def test_omni_preview(bits):
    env = dict(zip(FLAGS, bits))
    result = preview(**env, SINK_FUSION="1", OMNI_ROOT="/project/runtime03")
    if env["SHARE_FIA_TILING"] == "1" and env["OMNI_FIA"] == "0":
        assert result.returncode == 2
        assert "requires OMNI_FIA=1" in result.stderr
        assert not result.stdout
        return
    assert result.returncode == 0, result.stderr
    args = shlex.split(result.stdout)
    assert args.count("--additional-config") == 1
    assert json.loads(args[args.index("--additional-config") + 1]) == {
        "openpangu_fuse_mhc": True,
        "openpangu_paged_mla": True,
        "openpangu_kv_store": "paired",
        "openpangu_fuse_sink": True,
        "openpangu_pack_block_tables": True,
        **{key: True for name, key in FLAGS.items() if env[name] == "1"},
    }
    assert json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"] == 3
    assert args[args.index("--tensor-parallel-size") + 1] == "4"


@pytest.mark.parametrize("flag", FLAGS)
def test_omni_invalid_or_unsupported(flag):
    required = {"OMNI_FIA": "1"} if flag == "SHARE_FIA_TILING" else {}
    for extra in ({"PROFILE": "graph"}, {"TP": "2"}):
        assert preview(**required, **{flag: "1"}, **extra).returncode == 2
    assert preview(**required, **{flag: "true"}).returncode == 2


def test_omni_defaults_off():
    baseline = preview()
    assert baseline.returncode == 0
    assert baseline.stdout == preview(**dict.fromkeys(FLAGS, "0")).stdout
    assert all(key not in baseline.stdout for key in FLAGS.values())
    assert preview(SHARE_FIA_TILING="1").returncode == 2
    assert preview(OMNI_PREFILL_FIA="1").returncode == 0


def test_omni_runtime_path():
    for root in ("relative", "/project/../tmp", "/project/runtime:/tmp"):
        assert preview(OMNI_FIA="1", OMNI_ROOT=root).returncode == 2
        assert preview(OMNI_PREFILL_FIA="1", OMNI_ROOT=root).returncode == 2
    assert preview(OMNI_MHC="1").returncode == 0
    assert preview(OMNI_ROOT="/project/unused").stdout == preview().stdout
