# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for hybrid HBM -> DDR joint prefix lookup and EAGLE cursor fix."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_scheduler as sched_mod
import vllm_ascend.patch.platform.patch_kv_offload_joint_lookup as patch_mod


def test_resolve_eagle_group_ids() -> None:
    kv_cfg = SimpleNamespace(
        eagle_attn_layer_names=["draft.layers.0.self_attn"],
        kv_cache_groups=[
            SimpleNamespace(layer_names=["model.layers.0.self_attn"]),
            SimpleNamespace(layer_names=["draft.layers.0.self_attn"]),
        ],
    )
    assert sched_mod.resolve_eagle_group_ids(None, kv_cfg) == frozenset()
    assert (
        sched_mod.resolve_eagle_group_ids(
            SimpleNamespace(speculative_config=SimpleNamespace(use_eagle=lambda: False)),
            kv_cfg,
        )
        == frozenset()
    )
    assert (
        sched_mod.resolve_eagle_group_ids(
            SimpleNamespace(speculative_config=SimpleNamespace(use_eagle=lambda: True)),
            kv_cfg,
        )
        == frozenset({1})
    )

    # Fallback heuristic when eagle_attn_layer_names is not populated on kv_cache_config.
    kv_cfg_fallback = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["model.layers.0.self_attn"]),
            SimpleNamespace(layer_names=["model.mtp_layers.0.self_attn"]),
        ],
    )
    assert (
        sched_mod.resolve_eagle_group_ids(
            SimpleNamespace(speculative_config=SimpleNamespace(method="deepseek_mtp")),
            kv_cfg_fallback,
        )
        == frozenset({1})
    )


def test_storeable_num_chunks_excludes_eagle_volatile_tail() -> None:
    group_cfg_main = SimpleNamespace(group_idx=0, tokens_per_chunk=32)
    group_cfg_eagle = SimpleNamespace(group_idx=1, tokens_per_chunk=32)
    group_state = SimpleNamespace(
        block_ids=[1, 2, 3, 4],
        offload_keys=["k0", "k1", "k2", "k3"],
    )
    eagle_ids = frozenset({1})

    # Main group: all 3 full chunks are storable at 96 tokens.
    assert (
        sched_mod.storeable_num_chunks(
            group_cfg_main, group_state, 96, blocks_per_chunk=1, eagle_group_ids=eagle_ids
        )
        == 3
    )
    # EAGLE group: volatile trailing chunk is excluded -> only 2 chunks at 96 tokens.
    assert (
        sched_mod.storeable_num_chunks(
            group_cfg_eagle, group_state, 96, blocks_per_chunk=1, eagle_group_ids=eagle_ids
        )
        == 2
    )
    # At 32 tokens (1 chunk), EAGLE group stores 0 so cursor stays at 0 and
    # does not skip chunk 0 on the next step.
    assert (
        sched_mod.storeable_num_chunks(
            group_cfg_eagle, group_state, 32, blocks_per_chunk=1, eagle_group_ids=eagle_ids
        )
        == 0
    )
    # Next step reaches 64 tokens -> chunk 0 is now stable and storable!
    assert (
        sched_mod.storeable_num_chunks(
            group_cfg_eagle, group_state, 64, blocks_per_chunk=1, eagle_group_ids=eagle_ids
        )
        == 1
    )


def _make_hybrid_scheduler_for_lookup(ddr_hits: dict[tuple[int, int], bool]):
    """Build a minimal AscendOffloadingConnectorScheduler double for joint lookup tests."""
    sched = sched_mod.AscendOffloadingConnectorScheduler.__new__(
        sched_mod.AscendOffloadingConnectorScheduler
    )
    g0 = SimpleNamespace(
        group_idx=0,
        tokens_per_block=32,
        tokens_per_chunk=32,
        sliding_window_size_in_chunks=None,
        manager_cls=object,
        cache_hit_first_chunk=lambda _n: None,
        load_window_size_in_chunks=lambda _n: None,
    )
    g1 = SimpleNamespace(
        group_idx=1,
        tokens_per_block=32,
        tokens_per_chunk=32,
        sliding_window_size_in_chunks=None,
        manager_cls=object,
        cache_hit_first_chunk=lambda _n: None,
        load_window_size_in_chunks=lambda _n: None,
    )
    sched.config = SimpleNamespace(
        kv_group_configs=(g0, g1),
        tokens_per_hash=32,
        blocks_per_chunk=1,
        num_workers=1,
    )
    sched._eagle_group_ids = frozenset()
    sched._per_group_local_tokens = {}
    sched._sliding_window_groups = ()
    sched._full_attention_groups = (0, 1)
    sched._lookup_groups = (0, 1)
    sched._mamba_align_size = None
    sched._chunks_being_loaded = set()

    def _maximal_prefix_lookup(
        offload_keys, req_context, req, group_config, start_chunk_idx, *, probe
    ):
        hits = 0
        for offset, _key in enumerate(offload_keys):
            if ddr_hits.get((group_config.group_idx, start_chunk_idx + offset), False):
                hits += 1
            else:
                break
        probe.num_readable_prefix_chunks = hits
        return hits

    sched._maximal_prefix_lookup = _maximal_prefix_lookup
    return sched


def test_hybrid_joint_lookup_continues_each_group_from_own_hbm_start() -> None:
    """Group 0 (FA) has HBM hit [0, 64) and DDR hit only at chunk 2 [64, 96).
    Group 1 (Mamba) has HBM hit [0, 32) and DDR hits at chunks 1 & 2 [32, 96).
    Joint lookup must return 64 external tokens (total 96) instead of 0."""
    ddr_hits = {
        (0, 1): False,  # Absent in DDR because it's already in HBM!
        (0, 2): True,
        (1, 1): True,
        (1, 2): True,
    }
    sched = _make_hybrid_scheduler_for_lookup(ddr_hits)

    req = SimpleNamespace(
        request_id="req-1",
        num_tokens=96,
        block_hashes=[b"h0", b"h1", b"h2"],
        local_computed_tokens_per_group=(64, 32),
    )
    sched._capture_per_group_local_tokens(req)
    assert req.local_computed_tokens_per_group is None

    req_status = SimpleNamespace(
        req=req,
        num_locally_computed_tokens=32,
        max_load_tokens=None,
        group_states=[
            SimpleNamespace(offload_keys=["g0_c0", "g0_c1", "g0_c2"], lookup_hit_end_chunk_idx=0),
            SimpleNamespace(offload_keys=["g1_c0", "g1_c1", "g1_c2"], lookup_hit_end_chunk_idx=0),
        ],
        make_req_context=lambda _f=None: None,
    )
    probe = SimpleNamespace(
        load_tier_filter=None,
        num_readable_prefix_chunks=0,
        readable_full_attention_boundary=None,
    )

    num_hit_tokens, _ = sched._lookup_complete_chunks(req_status, probe=probe)
    assert num_hit_tokens == 64


def test_hybrid_joint_lookup_hbm_covered_group_is_not_a_miss() -> None:
    """Group 0 HBM already covers up to 64 tokens (the full prompt).
    Group 1 HBM covers 32 tokens and DDR covers [32, 64).
    Empty DDR slice for group 0 must not abort the hit."""
    ddr_hits = {
        (1, 1): True,
    }
    sched = _make_hybrid_scheduler_for_lookup(ddr_hits)

    req = SimpleNamespace(
        request_id="req-2",
        num_tokens=64,
        block_hashes=[b"h0", b"h1"],
        local_computed_tokens_per_group=(64, 32),
    )
    sched._capture_per_group_local_tokens(req)

    req_status = SimpleNamespace(
        req=req,
        num_locally_computed_tokens=32,
        max_load_tokens=None,
        group_states=[
            SimpleNamespace(offload_keys=["g0_c0", "g0_c1"], lookup_hit_end_chunk_idx=0),
            SimpleNamespace(offload_keys=["g1_c0", "g1_c1"], lookup_hit_end_chunk_idx=0),
        ],
        make_req_context=lambda _f=None: None,
    )
    probe = SimpleNamespace(
        load_tier_filter=None,
        num_readable_prefix_chunks=0,
        readable_full_attention_boundary=None,
    )

    num_hit_tokens, _ = sched._lookup_complete_chunks(req_status, probe=probe)
    assert num_hit_tokens == 32


def test_hybrid_update_state_after_alloc_loads_per_group_missing_suffix() -> None:
    """Group 0 has 2 HBM blocks [0, 64); Group 1 has 1 HBM block [0, 32).
    With num_external_tokens=64 (total 96), Group 0 loads only block 2 (1 block)
    and Group 1 loads blocks 1..2 (2 blocks)."""
    sched = _make_hybrid_scheduler_for_lookup({})
    sched._current_batch_sync_loads = set()
    sched._current_batch_write_candidate_block_ids = set()
    sched._current_batch_load_jobs = {}
    sched._job_statuses = {}
    sched._store_handlers = {}
    sched._generate_job_id = lambda: 7
    sched.manager = MagicMock()
    sched.manager.prepare_load.return_value = "src_spec"

    def _group_load_keys(req_status, group_config, group_state, num_cached_tokens, start_chunk_idx):
        num_chunks = num_cached_tokens // group_config.tokens_per_chunk
        keys = list(group_state.offload_keys[start_chunk_idx:num_chunks])
        positions = [
            (idx + 1) * group_config.tokens_per_chunk
            for idx in range(start_chunk_idx, num_chunks)
        ]
        return keys, positions

    sched._group_load_keys = _group_load_keys

    req = SimpleNamespace(
        request_id="req-3",
        num_tokens=96,
        local_computed_tokens_per_group=(64, 32),
    )
    sched._capture_per_group_local_tokens(req)

    req_status = SimpleNamespace(
        req=req,
        num_locally_computed_tokens=32,
        partial_tail_boundary=None,
        load_key_ranges=[],
        transfer_jobs=set(),
        committed_plan=None,
        group_states=[
            SimpleNamespace(offload_keys=["g0_c0", "g0_c1", "g0_c2"]),
            SimpleNamespace(offload_keys=["g1_c0", "g1_c1", "g1_c2"]),
        ],
        make_req_context=lambda: "ctx",
    )
    sched._req_status = {"req-3": req_status}

    def _blk(bid: int, hashed: bool):
        return SimpleNamespace(block_id=bid, is_null=False, block_hash=(b"x" if hashed else None))

    blocks = SimpleNamespace(
        blocks=(
            [_blk(10, True), _blk(11, True), _blk(12, False)],
            [_blk(20, True), _blk(21, False), _blk(22, False)],
        )
    )

    sched._update_state_after_alloc(req, blocks, num_external_tokens=64)

    keys_loaded, positions_loaded, _ = sched.manager.prepare_load.call_args.args
    assert keys_loaded == ["g0_c2", "g1_c1", "g1_c2"]
    assert positions_loaded == [96, 64, 96]

    job = sched._current_batch_load_jobs[7]
    assert job.dst_spec.block_ids == [12, 21, 22]
    assert job.dst_spec.group_sizes == [1, 2]
    assert job.dst_spec.block_indices == [2, 1]


def test_patch_kv_offload_joint_lookup_records_per_group_hits() -> None:
    """Hybrid KVCacheManager patch exposes per-group HBM hits on request and
    returns scalar min to Core."""
    coordinator = patch_mod.HybridKVCacheCoordinator.__new__(
        patch_mod.HybridKVCacheCoordinator
    )
    coordinator.full_attention_group_id = 0
    coordinator.scheduler_block_size = 32
    coordinator.find_longest_cache_hit_per_group = lambda hashes, max_len, num_toks: (
        [["b0", "b1"], ["m0"]],
        [64, 32],
    )

    mgr = SimpleNamespace(
        _ascend_is_offloading_connector=True,
        coordinator=coordinator,
        kv_cache_config=SimpleNamespace(
            has_mamba_layers=True,
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=32)),
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=32)),
            ],
        ),
        empty_kv_cache_blocks=SimpleNamespace(blocks=([], [])),
        prefix_cache_lookup_enabled=lambda _req: True,
        create_kv_cache_blocks=lambda computed: SimpleNamespace(blocks=tuple(computed)),
    )
    req = SimpleNamespace(
        block_hashes=[b"h0", b"h1"],
        num_tokens=96,
        get_max_cache_hit_length=lambda _m=None: 95,
    )

    blocks, num_local, boundary = patch_mod._patched_get_computed_blocks(mgr, req)
    assert num_local == 32
    assert boundary == 0
    assert req.local_computed_tokens_per_group == (64, 32)
    assert len(blocks.blocks[0]) == 2
    assert len(blocks.blocks[1]) == 1
