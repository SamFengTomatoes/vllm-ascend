# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenPangu MTP3, using Ascend's rolling-window proposer."""

from vllm_ascend.spec_decode.eagle_proposer import AscendEagleProposer
from vllm_ascend.spec_decode.step3p5 import AscendStep3p5MTPProposer


class AscendOpenPanguMTPProposer(AscendStep3p5MTPProposer):
    # Keep the target TP/EP settings. The predictors load BF16 from the same
    # snapshot and select the step-specific embedding and head themselves.
    def _create_draft_vllm_config(self):
        config = AscendEagleProposer._create_draft_vllm_config(self)
        config.quant_config = None
        return config

    def _maybe_share_embeddings(self, target_language_model):
        pass

    def _maybe_share_lm_head(self, model):
        pass

    def _build_step_attn_metadatas(self, common_attn_metadata, *, graph_capture=False):
        # Each step uses both a sliding KV table and a MoME state table.
        # Layers in a shared cache group consume the same live metadata.
        groups = []
        layers = {}
        for group in self.draft_attn_groups:
            common = self._common_attn_metadata_for_group(common_attn_metadata, group)
            builder = group.get_metadata_builder()
            meta = builder.build(0, common)
            groups.append(meta)
            for name in group.layer_names:
                layers[name] = meta
        return groups, [layers.copy() for _ in range(self.num_speculative_tokens)]

    # Flash uses device-side SFA lengths and persistent block tables. No
    # host-side fused-infer-attention parameter update tasks were recorded.
    def _maybe_update_metadata(self, att_backend, multi_steps_attn_metadata):
        pass

    def _update_full_graph_params(self, forward_context, num_tokens, draft_attn_metadatas=None):
        pass
