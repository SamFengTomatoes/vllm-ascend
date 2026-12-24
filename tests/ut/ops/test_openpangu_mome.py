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
    with pytest.raises(ValueError, match="contiguous"):
        openpangu_mome(x, weight, state[::2], offsets, empty, empty)
    with pytest.raises(ValueError, match="dtype"):
        openpangu_mome(x, weight, state.half(), offsets, empty, empty)
    with pytest.raises(ValueError, match="slot"):
        openpangu_mome(x, weight, state, empty, empty, empty)
    with pytest.raises(ValueError, match="metadata"):
        openpangu_mome(torch.ones(1, 8), weight, state, offsets, empty, empty)
