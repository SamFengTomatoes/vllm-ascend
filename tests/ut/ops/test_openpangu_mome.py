# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.openpangu_mome import openpangu_mome, pack_mome_weight


def test_pack_weight():
    kernel = torch.arange(24).view(8, 1, 3)
    packed = pack_mome_weight(kernel)
    assert packed.is_contiguous()
    torch.testing.assert_close(packed[2], kernel[:, 0, 2])
    for shape in ((8, 1, 4), (8, 3), (8, 2, 3)):
        with pytest.raises(ValueError):
            pack_mome_weight(torch.empty(shape))


def test_empty_batch_and_invalid_state():
    x = torch.empty(0, 8)
    weight = torch.empty(3, 8)
    state = torch.ones(4, 2, 8)
    offsets = torch.zeros(1, dtype=torch.int32)
    empty = offsets[:0]
    result = openpangu_mome(x, weight, state, offsets, empty, empty)
    assert result.shape == x.shape
    torch.testing.assert_close(state, torch.ones_like(state))
    with pytest.raises(ValueError, match="MoME state"):
        openpangu_mome(x, weight, state[:, :1], offsets, empty, empty)
    with pytest.raises(ValueError, match="dtype"):
        openpangu_mome(x, weight, state.half(), offsets, empty, empty)
    with pytest.raises(ValueError, match="slot"):
        openpangu_mome(x, weight, state, empty, empty, empty)
    with pytest.raises(ValueError, match="metadata"):
        openpangu_mome(torch.ones(1, 8), weight, state, offsets, empty, empty)


def test_strided_writeback(monkeypatch):
    import sys
    from types import SimpleNamespace

    def mock_conv(x, weight, bias, *, conv_states, cache_indices, **kwargs):
        assert conv_states.shape == (3, 2, 8)
        assert conv_states.is_contiguous()
        assert cache_indices.tolist() == [1, 2]
        assert conv_states[1, 0, 0] == 3
        assert conv_states[2, 0, 0] == 1
        conv_states[1].fill_(11)
        conv_states[2].fill_(13)
        return torch.zeros_like(x)

    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", SimpleNamespace(causal_conv1d_fn=mock_conv))
    pages = torch.arange(6, dtype=torch.float32)[:, None, None].expand(6, 5, 8).clone()
    expected = pages.clone()
    expected[3, 1:3] = 11
    expected[1, 1:3] = 13
    x = torch.randn(2, 8)
    output = openpangu_mome(
        x,
        torch.zeros(3, 8),
        pages[:, 1:3],
        torch.tensor([0, 1, 2]),
        torch.tensor([3, 1]),
        torch.ones(2, dtype=torch.int32),
    )
    torch.testing.assert_close(output, x)
    torch.testing.assert_close(pages, expected)
