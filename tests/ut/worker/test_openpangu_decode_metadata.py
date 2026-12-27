# SPDX-License-Identifier: Apache-2.0
"""Exercise the Target runner without creating a model or allocating NPU memory."""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


@pytest.mark.parametrize("mode", ["full", "async", "capture", "disabled", "eager", "partial"])
def test_target_metadata_reuse(monkeypatch, mode):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda x: x.clone())
    flags = {"openpangu_paged_mla": True, "openpangu_share_decode_metadata": mode != "disabled"}
    model = NS(hf_text_config=NS(model_type="openpangu_v2"), runner_type="generate")
    config = NS(additional_config=flags, model_config=model)
    spec = NS(parallel_drafting=False, num_speculative_tokens=3)
    args = dict(block_size=128, num_kv_heads=1, head_size=352, dtype=torch.bfloat16)
    specs = [FullAttentionSpec(**args), SlidingWindowSpec(**args, sliding_window=512)]
    tables, groups, builders = [], [], []
    for i, cache in enumerate(specs):
        builder = object.__new__(AscendAttentionMetadataBuilder)
        builder.pcp_enabled = False
        builder.decode_threshold = 4
        builder.kv_cache_spec = cache
        builder.speculative_config = spec
        builder.vllm_config = config
        builder.model_config = model
        builder.device = torch.device("cpu")
        builder.attn_mask_builder = NS(get_attention_mask=lambda *_: None)
        builders.append([NS(layer_names=[str(i)], get_metadata_builder=lambda _, b=builder: b)])
        groups.append(NS(kv_cache_spec=cache))
        table = torch.full((8, 16), i + 1, dtype=torch.int32)
        slots = torch.full((32,), 10 + i, dtype=torch.int32)
        tables.append(NS(get_device_tensor=lambda t=table: t, slot_mapping=NS(gpu=slots)))

    q = torch.arange(0, 33, 4, dtype=torch.int32)
    lengths = torch.arange(8192, 8200, dtype=torch.int32)
    runner = NS(
        vllm_config=config,
        model_config=model,
        kv_cache_config=NS(kv_cache_groups=groups),
        attn_groups=builders,
        sparse_kv_offload_enabled=False,
        sparse_kv_offload_config=NS(use_fused_copy_sfa=False),
        device_metadata_executor=None,
        device_metadata_providers=None,
        max_model_len=131072,
        max_num_reqs=8,
        optimistic_seq_lens_cpu=lengths,
        seq_lens=lengths.clone(),
        use_dcp=False,
        use_async_scheduling=mode == "async",
        use_async_spec_decode=mode == "async",
        is_mm_prefix_lm=False,
        use_compress=False,
        _has_gdn=False,
        actual_seq_lengths_q=q[1:].tolist(),
        query_start_loc=NS(cpu=q, gpu=q.clone()),
        positions=torch.arange(32),
        attn_state=None,
        uniform_decode_query_len=4,
        decode_token_per_req=4,
        speculative_config=spec,
        drafter=None,
        _offload_req_ids_tensor=None,
        _offload_token_to_req=None,
        _offload_pool_slots=None,
        _offload_pool_active=None,
        _copy_sfa_need_eager_tail_restore=False,
        _get_encoder_seq_lens=lambda *_: (None, None),
        _maybe_eager_restore_copy_sfa_tails=lambda _: None,
        input_batch=NS(
            block_table=tables, num_computed_tokens_cpu_tensor=lengths, num_prompt_tokens_cpu_tensor=lengths
        ),
    )
    n = 4 if mode == "partial" else 8
    for _ in range(2):
        lengths.add_(1)
        metadata, _ = NPUModelRunner._build_attention_metadata(
            runner,
            num_reqs=n,
            num_tokens=4 * n,
            max_query_len=4,
            use_spec_decode=True,
            for_cudagraph_capture=mode == "capture",
            cudagraph_runtime_mode=CUDAGraphMode.NONE if mode == "eager" else CUDAGraphMode.FULL,
        )
        first, second = metadata["0"], metadata["1"]
        assert (first.query_start_loc.data_ptr() == second.query_start_loc.data_ptr()) == (mode == "full")
        assert second.query_start_loc_gpu.data_ptr() == runner.query_start_loc.gpu.data_ptr()
        assert second.seq_lens_list == lengths[:n].tolist()
        assert first.seq_lens_list is not second.seq_lens_list
        assert first.qfa_metadata_cache is not second.qfa_metadata_cache
        assert second.block_tables.data_ptr() == tables[1].get_device_tensor().data_ptr()
        assert second.slot_mapping.data_ptr() == tables[1].slot_mapping.gpu.data_ptr()
