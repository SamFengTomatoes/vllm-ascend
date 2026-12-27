# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-table storage must be stable before graph capture, even through a partial commit."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, MambaSpec

from vllm_ascend.worker import block_table as bt


def make_tables(pack=True, widths=(1024,) * 34, dcp=1, partition=False):
    attention = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=352, dtype=torch.bfloat16)
    state = MambaSpec(
        block_size=128,
        shapes=((6, 1024), (6, 512), (6, 1536)),
        dtypes=(torch.bfloat16,) * 3,
        mamba_cache_mode="all",
        page_size_padded=180224,
    )
    groups = [KVCacheGroupSpec([str(i)], attention if i < 17 else state) for i in range(len(widths))]
    with patch.object(bt, "get_dcp_group", return_value=SimpleNamespace(world_size=dcp, rank_in_group=0)):
        return bt.MultiGroupBlockTable(
            max_num_reqs=8,
            max_model_len=131072,
            max_num_batched_tokens=4096,
            pin_memory=False,
            device=torch.device("cpu"),
            block_sizes=[128] * len(widths),
            kernel_sizes=[128],
            max_num_blocks=list(widths),
            num_speculative_tokens=3,
            kv_cache_groups=groups,
            pack_block_tables=pack,
            partition_block_tables=partition,
        )


def test_full_partial_full_and_recycled_rows(monkeypatch):
    with torch.inference_mode():
        tables = make_tables()
    packed = tables._packed_tables
    assert packed is not None
    addresses = [t.get_device_tensor().data_ptr() for t in tables.block_tables]
    assert len(set(addresses)) == 34
    assert tables._fused_block_table_addrs.tolist() == addresses[:17]
    assert packed.cpu.shape == (34, 8, 1024)
    assert packed.cpu.data_ptr() != packed.gpu.data_ptr()
    calls = []
    original = bt.CpuGpuBuffer.copy_to_gpu

    def counted(self, n=None):
        calls.append(n)
        return original(self, n)

    monkeypatch.setattr(bt.CpuGpuBuffer, "copy_to_gpu", counted)
    for row in range(8):
        tables.add_row(tuple([100 * i + row + 1] for i in range(34)), row)
    tables.commit_block_table(8)
    assert calls == [None]
    assert torch.equal(packed.gpu, packed.cpu)
    for i, table in enumerate(tables.block_tables):
        assert table.get_device_tensor()[7, 0] == 100 * i + 8
        assert table.get_device_tensor().is_contiguous()
        assert table.get_cpu_tensor().data_ptr() == packed.cpu[i].data_ptr()
    calls.clear()
    previous = packed.gpu[:, 7].clone()
    tables.clear_row(7)
    tables.swap_row(0, 6)
    tables.move_row(6, 1)
    tables.append_row(tuple([20000 + i] for i in range(34)), 1)
    tables.commit_block_table(7)
    assert calls == [7] * 34
    assert torch.equal(packed.gpu[:, :7], packed.cpu[:, :7])
    assert torch.equal(packed.gpu[:, 7], previous)
    assert torch.equal(packed.gpu[:, 1, 1], torch.arange(34) + 20000)
    calls.clear()
    packed.gpu[:, 7].zero_()  # graph padding in the partial step
    tables.add_row(tuple([30000 + i] for i in range(34)), 7)
    tables.commit_block_table(8)
    assert calls == [None]
    assert torch.equal(packed.gpu, packed.cpu)
    assert torch.equal(packed.gpu[:, 7, 0], torch.arange(34) + 30000)
    assert [t.get_device_tensor().data_ptr() for t in tables.block_tables] == addresses


@pytest.mark.parametrize("options", [{"pack": False}, {"widths": (4, 5)}, {"widths": (8,)}, {"dcp": 2}])
def test_ineligible_layout_keeps_individual_tables(options):
    tables = make_tables(**options)
    assert tables._packed_tables is None
    tables.add_row(tuple([i + 1] for i in range(len(tables.block_tables))), 0)
    tables.commit_block_table(8)
    for i, table in enumerate(tables.block_tables):
        assert table.get_device_tensor()[0, 0] == i + 1


@pytest.mark.parametrize(
    "partition,pack,dcp,expected", [(True, True, 1, 2), (False, True, 1, 0), (True, False, 1, 0), (True, True, 2, 0)]
)
def test_partition_views(partition, pack, dcp, expected):
    widths = (1024,) * 17 + (1,) * 17
    tables = make_tables(pack, widths, dcp, partition)
    assert tables._packed_tables is None
    assert len(tables._table_partitions) == expected
    if dcp != 1:
        return
    addresses = [t.get_device_tensor().data_ptr() for t in tables.block_tables]
    assert tables._fused_block_table_addrs.tolist() == addresses[:17]
    for step, n in enumerate((8, 7, 8)):
        for row in range(8):
            tables.add_row(tuple([step * 1000 + row * 100 + i] for i in range(34)), row)
        tables.commit_block_table(n)
        for i, table in enumerate(tables.block_tables):
            view = table.get_device_tensor()
            assert view.data_ptr() == addresses[i]
            assert view.shape == (8, widths[i])
            assert torch.equal(view[:n], table.get_cpu_tensor()[:n])
            if n == 7:
                assert view[7, 0] == 700 + i


def test_partition_rejects_incompatible_columns():
    for widths in ((1024,) * 17 + (2,) * 17, (1024,) * 16 + (512,) + (1,) * 17):
        assert not make_tables(widths=widths, partition=True)._table_partitions


def test_subclass_without_parent_init_can_commit():
    tables = object.__new__(bt.MultiGroupBlockTable)
    calls = []
    tables.block_tables = [SimpleNamespace(commit_block_table=calls.append)]
    tables.commit_block_table(7)
    assert calls == [7]
