"""BF16 decoder smoke and attention boundary checks with genuine checkpoint layers."""

import pytest
import torch
from offline_real import ROOT, compare, weights
from verify_devices import verified_devices
from vllm.model_executor.layers.openpangu_v2 import (
    OpenPanguReferenceDecoderLayer,
    OpenPanguReferenceMLA,
)
from vllm.transformers_utils.config import get_config


@torch.inference_mode()
def test_decoder_blocks():
    cfg = get_config(ROOT, trust_remote_code=False)
    device = f"npu:{verified_devices()[0]}"
    ids = torch.tensor([cfg.bos_token_id, 12, 88, 121, 7, 9, 5, 20, 34])
    embedding = weights("model.embed_tokens.")["weight"][ids]
    x = embedding[:, None].expand(-1, cfg.mhc_num_stream, -1).contiguous().to(device)
    for i in range(4):
        with torch.device("meta"):
            layer = OpenPanguReferenceDecoderLayer(cfg, i)
        params = weights(f"model.layers.{i}.")
        layer.load_state_dict(params, strict=True, assign=True)
        layer.to(device)
        del params
        full, _ = layer(x)
        a, state = layer(x[:-1])
        b, state = layer(x[-1:], state)
        assert state.length == len(x)
        compare(f"decoder {i} split", full, torch.cat([a, b]))
        print("loaded", i, len(layer.state_dict()), "tensors", flush=True)
        x = full
        del layer


@pytest.mark.parametrize("i,boundary", [(1, 512), (0, 2048)])
@torch.inference_mode()
def test_boundary(i, boundary):
    cfg = get_config(ROOT, trust_remote_code=False)
    device = f"npu:{verified_devices()[0]}"
    with torch.device("meta"):
        layer = OpenPanguReferenceMLA(cfg, i)
    layer.load_state_dict(weights(f"model.layers.{i}.self_attn."), strict=True, assign=True)
    layer.to(device)
    torch.manual_seed(42)
    x = torch.randn(boundary + 3, cfg.hidden_size, dtype=torch.bfloat16).to(device)
    state = None
    for chunk in x[: boundary - 1].split(256):
        _, state = layer(chunk, state)
    suffix = x[boundary - 1 :]
    full, last = layer(suffix, state)
    parts = []
    for chunk in suffix.split(1):
        out, state = layer(chunk, state)
        parts.append(out)
    assert last.length == state.length == len(x)
    assert len(state.latent) == (511 if i == 1 else len(x))
    compare(f"boundary {boundary}", full, torch.cat(parts))
