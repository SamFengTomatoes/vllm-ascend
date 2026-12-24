"""Compare the packed AscendC operator with independent checkpoint MoME histories."""

import pytest
import torch
from offline_real import weights
from verify_devices import verified_devices


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("name", ["qa_conv", "compresskv_conv", "o_conv"])
@torch.inference_mode()
def test_mome_npu(name, strided):
    from vllm.model_executor.layers.openpangu_v2 import OpenPanguMoME

    from vllm_ascend.ops import openpangu_mome as backend
    from vllm_ascend.ops.openpangu_mome import openpangu_mome, pack_mome_weight

    assert backend.__file__.startswith("/project/src/vllm-ascend/")
    device = f"npu:{verified_devices()[0]}"
    w = weights(f"model.layers.0.self_attn.{name}.")["weight"]
    c = w.shape[0]
    ref = OpenPanguMoME(c, 3).bfloat16()
    ref.weight.copy_(w)
    packed = pack_mome_weight(w.to(device))
    torch.manual_seed(112)
    state = torch.full((5, 2, c), 3.0, dtype=w.dtype, device=device)
    if strided:
        pages = torch.full((5, 5, c), 3.0, dtype=w.dtype, device=device)
        state = pages[:, 1:3]
    histories = {}

    def meta(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    for sizes, slots, flags in [
        ([5, 1, 8], [2, 4, 1], [0, 0, 0]),
        ([3, 1, 7], [4, 1, 2], [1, 1, 1]),
        ([1, 1, 1], [2, 1, 4], [1, 1, 1]),
        ([1, 2], [4, 2], [0, 1]),
    ]:
        x = torch.randn(sum(sizes), c, dtype=w.dtype)
        expected = []
        offsets = [0]
        for part, slot, flag in zip(x.split(sizes), slots, flags):
            y, histories[slot] = ref(part, histories[slot] if flag else None)
            expected.append(y)
            offsets.append(offsets[-1] + len(part))
        actual = openpangu_mome(x.to(device), packed, state, meta(offsets), meta(slots), meta(flags))
        for slot, h in histories.items():
            torch.testing.assert_close(state[slot].cpu(), h, atol=0, rtol=0)
        for slot in (0, 3):
            assert state[slot].cpu().eq(3.0).all()
        if strided:
            assert pages[:, :1].cpu().eq(3.0).all()
            assert pages[:, 3:].cpu().eq(3.0).all()
        predicted = torch.cat(expected).float()
        observed = actual.cpu().float()
        error = (predicted - observed).norm() / predicted.norm()
        print(name, sizes, "relative_l2", float(error), flush=True)
        assert error < 0.005
