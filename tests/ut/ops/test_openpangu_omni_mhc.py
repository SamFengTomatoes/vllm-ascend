# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for the optional intra-block OpenPangu Mega mHC path."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

OPS = Path(__file__).resolve().parents[3] / "vllm_ascend" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def mhc():
    return _load("openpangu_omni_mhc")


def _inputs():
    mixer = torch.nn.Module()
    mixer.streams, mixer.steps = 4, 20
    mixer.eps = mixer.norm_eps = 1e-6
    mixer.phi = NS(weight=torch.full((24, 10240), 2.0))
    mixer.norm_gamma = torch.full((10240,), 0.25)
    mixer.branch_alpha, mixer.branch_beta = torch.randn(3), torch.randn(24)
    post_norm = NS(weight=torch.full((2560,), 3, dtype=torch.bfloat16), variance_epsilon=1e-5)
    pre_norm = NS(weight=torch.full((2560,), 7, dtype=torch.bfloat16), variance_epsilon=1e-5)
    y = torch.randn(32, 2560, dtype=torch.bfloat16)
    streams = y[:, None, :].expand(-1, 4, -1)
    return mixer, y, streams, torch.randn(32, 4), torch.randn(32, 4, 4), post_norm, pre_norm


@pytest.mark.parametrize("fuse,omni,expected", [(False, True, False), (True, False, False), (True, True, True)])
def test_registered_hook(monkeypatch, mhc, fuse, omni, expected):
    registered = []
    base = type("Base", (), {"register_oot": staticmethod(registered.append)})
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.models.openpangu_v2", NS(OpenPanguSlotConv=base, OpenPanguBlockMHC=base)
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.openpangu_omni_mhc", mhc)
    _load("openpangu_mome").register_openpangu_mome(fuse_mhc=fuse, omni_mhc=omni)
    assert len(registered) == 1 + int(fuse)
    assert hasattr(registered[-1], "try_post_pre") == expected
    if expected:
        assert registered[-1]().try_post_pre.__func__ is mhc.try_mega_mhc


@pytest.mark.parametrize("cached", [False, True])
def test_warmup_gamma_order_and_all_outputs(mhc, cached):
    mixer, y, streams, post, mix, norm0, norm1 = _inputs()
    if cached:
        mixer.register_buffer("_hc_fn", torch.full((24, 10240), 0.5), persistent=False)
    original = getattr(mixer, "_hc_fn", None)
    scores = torch.randn_like(mix)
    residual = torch.randn_like(streams)
    mega = Mock(return_value=(y, post, scores, residual))
    normalize = Mock(return_value=mix)
    mhc._load_ops = Mock(return_value=(mega, normalize))

    assert mhc.try_mega_mhc(mixer, y[:8], streams[:8], post[:8], mix[:8], norm0, norm1, verify=False) is None
    mega.assert_not_called()
    addresses = [t.data_ptr() for t in mixer.buffers()]
    for _ in range(2):
        h, gate, matrix, new_streams = mhc.try_mega_mhc(mixer, y, streams, post, mix, norm0, norm1)
        assert h is y and gate is post and matrix is mix and new_streams is residual
        args = mega.call_args.args
        assert args[0] is y and args[1].is_contiguous() and args[2] is post and args[3] is mix
        torch.testing.assert_close(args[1], streams)
        assert args[4] is mixer._hc_fn
        if cached:
            assert args[4] is original
        assert args[5] is mixer.branch_alpha and args[6] is mixer.branch_beta
        assert args[9] is None
        torch.testing.assert_close(args[4], torch.full((24, 10240), 0.5))
        torch.testing.assert_close(args[7], norm1.weight.float())
        torch.testing.assert_close(args[8], norm0.weight.float())
        assert mega.call_args.kwargs == dict(norm_eps=1e-5, mhc_pre_norm_eps=1e-6, hc_eps=1e-6, compute_mode=0)
        assert normalize.call_args.args[0] is scores
        assert addresses == [t.data_ptr() for t in mixer.buffers()]
    assert normalize.call_count == 2 and not mixer.state_dict()


def test_cold_capture_falls_back_without_allocating(monkeypatch, mhc):
    mixer, y, streams, post, mix, norm0, norm1 = _inputs()
    y = NS(shape=y.shape, dtype=y.dtype, device=NS(type="npu"))
    monkeypatch.setattr(torch, "npu", NS(is_current_stream_capturing=lambda: True), raising=False)
    mhc._load_ops = Mock(side_effect=AssertionError("must not import during capture"))
    assert mhc.try_mega_mhc(mixer, y, streams, post, mix, norm0, norm1) is None
    assert not list(mixer.buffers())


def test_missing_vendor(monkeypatch, mhc):
    monkeypatch.setitem(sys.modules, "omni_custom_ops", None)
    monkeypatch.setattr(torch, "npu", NS(get_device_name=lambda _: "Ascend910B4"), raising=False)
    assert mhc._load_ops(type("Device", (), {"type": "npu"})()) is None
    assert mhc.try_mega_mhc(*_inputs()) is None


@pytest.mark.parametrize("reason", ["batch", "bias", "eps", "iterations", "shape", "dtype", "norm_eps"])
def test_incompatible_input(mhc, reason):
    mixer, y, streams, post, mix, norm0, norm1 = _inputs()
    if reason == "batch":
        y, streams, post, mix = y[:8], streams[:8], post[:8], mix[:8]
    elif reason == "bias":
        norm0.bias_loaded = True
    elif reason == "eps":
        norm1.variance_epsilon = 1e-6
    elif reason == "iterations":
        mixer.steps = 19
    elif reason == "shape":
        mixer.phi.weight = mixer.phi.weight[:4]
    elif reason == "dtype":
        mix = mix.bfloat16()
    elif reason == "norm_eps":
        mixer.norm_eps = 1e-5
    mhc._load_ops = Mock(side_effect=AssertionError("incompatible layout"))
    assert mhc.try_mega_mhc(mixer, y, streams, post, mix, norm0, norm1) is None
