# SPDX-License-Identifier: Apache-2.0
"""Check that Ascend's pre-copy path stages three unshifted states per request."""

from types import SimpleNamespace

import torch
from vllm.model_executor.layers.mamba.mamba_utils import get_ring_copy_spec
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.utils import CpuGpuBuffer

from vllm_ascend.patch.worker import patch_mamba_utils as pm


def test_mome_prefix_fork_resume_and_release(monkeypatch):
    shapes = ((6, 16), (6, 32), (6, 64))
    spec = MambaSpec(block_size=128, shapes=shapes, dtypes=(torch.bfloat16,) * 3, mamba_cache_mode="align")
    group = SimpleNamespace(kv_cache_spec=spec, layer_names=["layer.mome"])
    config = SimpleNamespace(kv_cache_groups=[group])
    pages = [torch.zeros((8, 1024), dtype=torch.bfloat16)[:, 32 : 32 + n * d].view(8, n, d) for n, d in shapes]
    context = {"layer.mome": SimpleNamespace(kv_cache=pages)}
    buffers = [
        CpuGpuBuffer(6, dtype=t, device=torch.device("cpu"), pin_memory=False)
        for t in (torch.int64, torch.int64, torch.int32)
    ]
    bufs = SimpleNamespace(
        mamba_group_ids=[0], mamba_spec=spec, src_ptrs=buffers[0], dst_ptrs=buffers[1], sizes=buffers[2], offset=0
    )
    batch = SimpleNamespace(req_ids=["resume", "fork"], num_accepted_tokens_cpu=[4, 2])
    reqs = {
        name: SimpleNamespace(num_computed_tokens=256, block_ids=[[0, 3, dest]])
        for name, dest in zip(batch.req_ids, [7, 1])
    }
    sched = SimpleNamespace(
        finished_req_ids={"old"},
        preempted_req_ids={"evicted"},
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids={"resume"}),
        num_scheduled_tokens={"resume": 4, "fork": 1},
    )
    indices = {"old": 1, "evicted": 2, "resume": 0}
    monkeypatch.setattr(pm, "_can_launch_triton_batch_memcpy", lambda: True)
    monkeypatch.setattr(pm.mamba_utils, "collect_mamba_copy_meta", pm._collect_mamba_copy_meta_with_layers)
    funcs = {spec.mamba_type: (get_ring_copy_spec,) * 3}
    pm.preprocess_mamba(sched, config, None, indices, batch, reqs, context, funcs, bufs)
    assert indices == {"resume": 2, "fork": 2}
    assert batch.num_accepted_tokens_cpu == [1, 1]
    assert bufs.offset == 6
    assert buffers[0].gpu.tolist() == [p[3].data_ptr() for p in pages] * 2
    assert buffers[1].gpu.tolist() == [p[i].data_ptr() for i in (7, 1) for p in pages]
    assert buffers[2].gpu.tolist() == [p[0].numel() * 2 for p in pages] * 2
    # The next step reorders the rows and stays on the same private pages.
    batch.req_ids.reverse()
    for name, req in reqs.items():
        req.num_computed_tokens += sched.num_scheduled_tokens[name]
    sched.scheduled_cached_reqs.resumed_req_ids.clear()
    pm.preprocess_mamba(sched, config, None, indices, batch, reqs, context, funcs, bufs)
    assert bufs.offset == 0
