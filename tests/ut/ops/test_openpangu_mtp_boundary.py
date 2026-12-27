# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the standalone OpenPangu diagnostic helper."""

import json

import pytest
import torch

from script.debug.probe_mtp_boundary import BoundaryProbe, projection_input, self_test


def test_injected_faults():
    self_test()


@pytest.mark.parametrize("mode", ["pad", "direct", "clone"])
@pytest.mark.parametrize("pad", [0, 2, -1])
def test_projection(mode, pad):
    layer = torch.nn.Identity()
    x = torch.arange(24, dtype=torch.bfloat16).view(3, 8)
    probe = BoundaryProbe("cpu", 5, 8)
    y = probe.project(layer, x, pad, mode)
    assert torch.equal(y, torch.nn.functional.pad(x, (0, 0, 0, pad)))
    if not pad and mode in ("direct", "clone"):
        assert (y.data_ptr() == x.data_ptr()) == (mode == "direct")
    report = probe.report([1])
    json.dumps(report)
    assert report["points"]["proj_input"]["changed_since_pad"] == 0
    assert not layer._forward_pre_hooks


def test_invalid_mode():
    with pytest.raises(ValueError, match="Unknown mode"):
        projection_input(torch.ones(1, 1), 0, "typo")


def test_cleanup_on_failure():
    class BrokenLayer(torch.nn.Module):
        def forward(self, x):
            raise RuntimeError("projection failed")

    layer = BrokenLayer()
    probe = BoundaryProbe("cpu", 1, 1)
    with pytest.raises(RuntimeError, match="projection failed"):
        probe.project(layer, torch.ones(1, 1, dtype=torch.bfloat16), 0)
    assert not layer._forward_pre_hooks
