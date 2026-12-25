"""Check the launcher's actual argv locally without Docker or device access."""

import json
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def argv(*, profiler=False, invalid=False, **env):
    script = ROOT / ("debug/serve_probe.sh" if profiler else "serve/openpangu.sh")
    result = subprocess.run(
        ["bash", str(script), "config"],
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
    )
    assert result.returncode == (2 if invalid else 0), (result, env)
    return shlex.split(result.stdout)


def arg(values, flag):
    assert values.count(flag) == 1
    return values[values.index(flag) + 1]


def main():
    for tp, dp, budget in [("4", "1", "4096"), ("2", "2", "4096")]:
        a = argv(TP=tp)
        assert a[:2] == ["vllm", "serve"]
        assert arg(a, "--tensor-parallel-size") == tp and arg(a, "--data-parallel-size") == dp
        assert arg(a, "--max-num-batched-tokens") == budget
        for flag in [
            "--no-async-scheduling",
            "--enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--enable-expert-parallel",
        ]:
            assert a.count(flag) == 1
        for flag, value in [
            ("--max-model-len", "131072"),
            ("--block-size", "128"),
            ("--max-num-seqs", "8"),
            ("--gpu-memory-utilization", "0.85"),
        ]:
            assert arg(a, flag) == value
        assert json.loads(arg(a, "--speculative-config")) == {"method": "mtp", "num_speculative_tokens": 3}
        assert json.loads(arg(a, "--compilation-config")) == {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [4, 8, 16, 32],
        }
        assert "--profiler-config" not in a
        assert "--cudagraph-metrics" not in a
        assert json.loads(arg(a, "--additional-config"))["openpangu_pack_block_tables"]
        base = argv(TP=tp, PACK_BLOCK_TABLES="0")
        assert not json.loads(arg(base, "--additional-config")).get("openpangu_pack_block_tables")
        assert "--cudagraph-metrics" not in base
        warm = argv(TP=tp, PREFIX_CACHING="1")
        assert warm.count("--enable-prefix-caching") == 1
        assert "--no-enable-prefix-caching" not in warm
        assert "--enable-prompt-tokens-details" in warm
        assert arg(warm, "--mamba-cache-mode") == "align"
        assert arg(warm, "--compilation-config") == arg(a, "--compilation-config")
        assert arg(warm, "--gpu-memory-utilization") == "0.85"
        full = argv(TP=tp, PREFIX_CACHING="1", MOME_MODE="all")
        assert arg(full, "--mamba-cache-mode") == "all"
        assert arg(full, "--mamba-block-size") == arg(full, "--block-size") == "128"
        for mode in ("paired", "legacy"):
            combo = argv(
                TP=tp, PREFIX_CACHING="1", MOME_MODE="all", KV_STORE=mode, SINK_FUSION="1", ASYNC_SCHEDULING="1"
            )
            assert combo.count("--async-scheduling") == 1 and "--no-async-scheduling" not in combo
            extra = json.loads(arg(combo, "--additional-config"))
            assert not extra.get("openpangu_pack_block_tables")
            assert "--cudagraph-metrics" not in combo
            assert extra["openpangu_fuse_sink"] and extra["openpangu_kv_store"] == mode
            assert arg(combo, "--compilation-config") == arg(a, "--compilation-config")
            assert arg(combo, "--mamba-cache-mode") == "all"
        b = argv(profiler=True, TP=tp)
        assert b[:-2] == a
        stacked = argv(profiler=True, TP=tp, PROFILE_STACK="1")
        assert stacked[:-2] == a
        assert json.loads(arg(stacked, "--profiler-config"))["torch_profiler_with_stack"]
        assert json.loads(arg(b, "--profiler-config"))["max_iterations"] == 3
    for mode in ("paired", "legacy"):
        assert json.loads(arg(argv(KV_STORE=mode), "--additional-config"))["openpangu_kv_store"] == mode
    assert arg(argv(BATCH_TOKENS="2048"), "--max-num-batched-tokens") == "2048"
    assert arg(argv(BATCH_TOKENS="512"), "--max-num-batched-tokens") == "512"
    assert arg(argv(PROFILE="graph", PREFIX_CACHING="1"), "--block-size") == "128"
    graph = argv(PROFILE="graph")
    assert "--speculative-config" not in graph
    assert json.loads(arg(graph, "--compilation-config"))["cudagraph_capture_sizes"] == [1, 2, 4, 8]
    for mode in ("hc", "reference", "trace"):
        assert "--enforce-eager" in argv(PROFILE=mode)
    for bad in (
        {"BATCH_TOKENS": "4097"},
        {"KV_STORE": "bad"},
        {"TP": "3"},
        {"SINK_FUSION": "2"},
        {"SINK_FUSION": "1", "PROFILE": "graph"},
        {"ASYNC_SCHEDULING": "2"},
        {"PREFIX_CACHING": "yes"},
        {"MOME_MODE": "all"},
        {"PREFIX_CACHING": "1", "MOME_MODE": "wrong"},
        {"PROFILE": "reference", "PREFIX_CACHING": "1"},
        {"NPUPROFILE": "2"},
        {"PACK_BLOCK_TABLES": "2"},
        {"PROFILE_STACK": "1"},
        {"PROFILE": "bad"},
        {"PORT": "65536"},
    ):
        argv(invalid=True, **bad)
    print("launcher arguments OK")


if __name__ == "__main__":
    main()
