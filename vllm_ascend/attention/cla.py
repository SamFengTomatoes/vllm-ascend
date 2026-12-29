# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Cross-Layer Attention (CLA) KV cache sharing and dual-branch gated fusion.

A CLA reuse layer shares its global KV cache with an earlier source layer
(via ``kv_sharing_target_layer_name``, eliminating duplicate global KV memory)
while maintaining a lightweight local sliding-window attention (SWA) branch
under a virtual layer name. The global and local outputs are combined via
per-query-head learned sigmoid gates (``CLAOutputGate``).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from vllm_ascend.attention.dsa_cache_dtype import tight_dsa_token_bytes


def get_cla_mapping(config: Any) -> dict[int, int]:
    """Expand ``config.cla_explicit_mapping`` into ``reuse_layer -> source_layer``.

    Each group's smallest layer ID is its source layer. Supports either a
    sequence of layer-ID groups (e.g. ``[[0, 1, 2], [3, 4]]``) or a dict whose
    items are ``(source, reuse)`` pairs.
    """
    raw_mapping = getattr(config, "cla_explicit_mapping", None) or []
    groups = raw_mapping.items() if isinstance(raw_mapping, dict) else raw_mapping
    num_hidden_layers = int(getattr(config, "num_hidden_layers", 0))
    mapping: dict[int, int] = {}
    for group in groups:
        if (
            not isinstance(group, (list, tuple))
            or len(group) < 2
            or any(type(layer) is not int for layer in group)
        ):
            raise ValueError(f"Invalid cla_explicit_mapping group: {group!r}")
        source = min(group)
        source_index = group.index(source)
        for index, reuse in enumerate(group):
            if index == source_index:
                continue
            if reuse in mapping:
                raise ValueError(f"Duplicate CLA reuse layer {reuse} in cla_explicit_mapping.")
            if not 0 <= source < reuse < num_hidden_layers:
                raise ValueError(
                    "CLA layer indices must satisfy 0 <= source < reuse < num_hidden_layers "
                    f"({num_hidden_layers}), got reuse={reuse}, source={source}."
                )
            mapping[reuse] = source
    return mapping


def resolve_cla_kv_sharing_target(prefix: str, source_layer_idx: int) -> str:
    """Return the vLLM attention layer name of the CLA source layer's KV cache."""
    layers_prefix = prefix.split(".layers.", 1)[0] if ".layers." in prefix else prefix
    return f"{layers_prefix}.layers.{source_layer_idx}.self_attn.attn"


def resolve_cla_swa_layer_name(prefix: str, config: Any, layer_idx: int) -> str:
    """Return the virtual layer name for a CLA reuse layer's local SWA cache.

    Placed past both the main decoder layers and any MTP/NextN draft layers so
    vLLM's KV cache binder assigns it an independent cache slot without
    colliding with real layer indices.
    """
    layers_prefix = prefix.split(".layers.", 1)[0] if ".layers." in prefix else prefix
    num_hidden_layers = int(getattr(config, "num_hidden_layers", 0))
    num_mtp_layers = int(getattr(config, "num_nextn_predict_layers", 0) or 0)
    virtual_layer_idx = num_hidden_layers + num_mtp_layers + int(layer_idx)
    return f"{layers_prefix}.cla_swa_layers.{virtual_layer_idx}.attn"


def compute_cla_swa_padded_page_size(
    config: Any,
    cache_config: Any,
    kv_dtype_size: int = 2,
    additional_config: dict[str, Any] | None = None,
) -> int | None:
    """Pad the local CLA SWA cache page to match the DSA group's physical page size.

    When DSA layers exist (``index_topk > 0``), their page also carries the
    indexer key. Padding the local SWA cache to the same byte width allows both
    groups to share a uniform physical block pool without shape mismatch.
    """
    if (getattr(config, "index_topk", 0) or 0) <= 0:
        return None
    block_size = int(getattr(cache_config, "block_size", 0))
    if block_size <= 0:
        raise ValueError(f"cache_config.block_size must be positive, got {block_size}")

    cache_dtype = getattr(cache_config, "cache_dtype", None)
    tight_bytes = tight_dsa_token_bytes(cache_dtype, additional_config)
    if tight_bytes is not None:
        return block_size * tight_bytes

    if cache_dtype not in (None, "auto", "bfloat16", "float16"):
        raise NotImplementedError(
            f"CLA local SWA page sizing is unsupported for cache_dtype={cache_dtype!r}."
        )
    kv_lora_rank = int(getattr(config, "kv_lora_rank", 512))
    qk_rope_head_dim = int(getattr(config, "qk_rope_head_dim", 64))
    index_head_dim = int(getattr(config, "index_head_dim", 128))
    head_size = kv_lora_rank + qk_rope_head_dim + index_head_dim
    return block_size * head_size * int(kv_dtype_size)


def _get_tp_rank_in_group() -> int:
    try:
        from vllm.distributed import get_tp_group

        return int(get_tp_group().rank_in_group)
    except Exception:
        return 0


class CLAOutputGate(nn.Module):
    """Apply a per-query-head sigmoid gate to one CLA attention branch."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_local_heads: int,
        quant_config: Any | None = None,
        prefix: str = "",
        disable_tp: bool = False,
        linear_cls: type[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_local_heads = int(num_local_heads)
        self.disable_tp = bool(disable_tp)

        if linear_cls is not None:
            self.w_gate = linear_cls(
                self.hidden_size,
                self.num_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.w_gate" if prefix else "w_gate",
                return_bias=False,
                disable_tp=self.disable_tp,
            )
        elif not self.disable_tp:
            try:
                from vllm.model_executor.layers.linear import ColumnParallelLinear

                self.w_gate = ColumnParallelLinear(
                    self.hidden_size,
                    self.num_heads,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.w_gate" if prefix else "w_gate",
                    return_bias=False,
                )
            except Exception:
                self.w_gate = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        else:
            self.w_gate = nn.Linear(self.hidden_size, self.num_heads, bias=False)

    def _project_gate(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = self.w_gate(hidden_states)
        if isinstance(out, tuple):
            out = out[0]
        return out

    def forward(self, hidden_states: torch.Tensor, attention_output: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self._project_gate(hidden_states))
        return self._apply_gate(gate, attention_output)

    def forward_cp(
        self,
        hidden_states: torch.Tensor,
        attention_output: torch.Tensor,
        sp_manager: Any,
    ) -> torch.Tensor:
        gate = torch.sigmoid(sp_manager.sp_to_cp(self._project_gate(hidden_states)))
        return self._apply_gate(gate, attention_output)

    def _apply_gate(self, gate: torch.Tensor, attention_output: torch.Tensor) -> torch.Tensor:
        if gate.shape[-1] != self.num_local_heads:
            head_start = _get_tp_rank_in_group() * self.num_local_heads
            gate = gate.narrow(-1, head_start, self.num_local_heads)
        value_dim = attention_output.shape[-1] // self.num_local_heads
        output = attention_output.view(-1, self.num_local_heads, value_dim)
        return (output * gate.unsqueeze(-1)).flatten(1)


class CLAReuseLayerMixin:
    """Mixin turning a dense/sparse MLA attention layer into a CLA reuse layer.

    Expected attributes on the host attention module before ``_init_cla_reuse``:
      - ``layer_idx`` (int)
      - ``hidden_size``, ``num_heads``, ``num_local_heads`` (int)
      - ``attn`` (inner attention module supporting ``kv_sharing_target_layer_name``)
    Optional attributes dropped when present (since global KV comes from source):
      - ``kv_a_proj_with_mqa``, ``kv_a_layernorm``
    """

    def _init_cla_reuse(
        self,
        config: Any,
        prefix: str,
        cache_config: Any | None = None,
        quant_config: Any | None = None,
        *,
        disable_tp: bool = False,
        gate_linear_cls: type[nn.Module] | None = None,
        additional_config: dict[str, Any] | None = None,
    ) -> None:
        mapping = get_cla_mapping(config)
        if self.layer_idx not in mapping:
            raise ValueError(
                f"Layer {self.layer_idx} is not a CLA reuse layer; "
                f"cla_explicit_mapping covers {sorted(mapping)}."
            )
        window = getattr(config, "cla_swa_gate_window", None)
        if window is None or int(window) <= 0:
            raise ValueError(
                "cla_swa_gate_window must be a positive integer to size a CLA layer's "
                "local sliding-window branch."
            )

        self.cla_source_layer_idx: int = mapping[self.layer_idx]
        self.is_cla_fa_metadata_producer: bool = self.layer_idx == min(mapping)
        self.cla_swa_gate_window: int = int(window)

        # Drop redundant global KV projection modules; weights live on the source layer.
        for redundant_attr in ("kv_a_proj_with_mqa", "kv_a_layernorm"):
            if hasattr(self, redundant_attr):
                delattr(self, redundant_attr)

        # Bind the global branch to the source layer's KV cache (zero duplicate global KV).
        target_name = resolve_cla_kv_sharing_target(prefix, self.cla_source_layer_idx)
        self.cla_kv_sharing_target_layer_name: str = target_name
        if hasattr(self, "attn") and self.attn is not None:
            self.attn.kv_sharing_target_layer_name = target_name

        # Virtual layer name & padded page size for the local SWA branch.
        self.cla_swa_attn_name: str = resolve_cla_swa_layer_name(prefix, config, self.layer_idx)
        self.cla_swa_page_size_padded: int | None = (
            compute_cla_swa_padded_page_size(
                config,
                cache_config,
                additional_config=additional_config,
            )
            if cache_config is not None
            else None
        )

        # Per-head learned gates combining the global shared branch and local SWA branch.
        self.swa_gate_global = CLAOutputGate(
            self.hidden_size,
            self.num_heads,
            self.num_local_heads,
            quant_config=quant_config,
            prefix=f"{prefix}.swa_gate_global",
            disable_tp=disable_tp,
            linear_cls=gate_linear_cls,
        )
        self.swa_gate_local = CLAOutputGate(
            self.hidden_size,
            self.num_heads,
            self.num_local_heads,
            quant_config=quant_config,
            prefix=f"{prefix}.swa_gate_local",
            disable_tp=disable_tp,
            linear_cls=gate_linear_cls,
        )

    def cla_metadata_key(self, caller: str) -> tuple[str, int]:
        """Key this CLA layer's local SWA tiling metadata separately from plain SWA layers."""
        return (f"cla_{caller}", self.cla_swa_gate_window - 1)

    def combine_cla_branches(
        self,
        x: torch.Tensor,
        global_output: torch.Tensor,
        local_output: torch.Tensor,
    ) -> torch.Tensor:
        """Combine global shared-cache output and local SWA output via sigmoid gates."""
        return self.swa_gate_global(x, global_output) + self.swa_gate_local(x, local_output)
