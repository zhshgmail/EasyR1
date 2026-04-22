# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-torch reimplementations of flash_attn.bert_padding helpers for NPU.

flash_attn is a CUDA-only package; on NPU its helper utilities
(pad_input / unpad_input / index_first_axis) need a pure-torch backend.
Semantics match flash_attn.bert_padding on the shapes used by EasyR1.
"""

from typing import Tuple

import torch


def index_first_axis(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather along the first axis, preserving trailing shape.

    Equivalent to flash_attn.bert_padding.index_first_axis: given a tensor of
    shape (N, ...) and indices of shape (M,), return tensor[indices] with
    shape (M, ...).
    """
    return tensor[indices]


def unpad_input(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Flatten a padded batch (B, S, ...) into (total_nnz, ...) using mask.

    Returns: (unpadded, indices, cu_seqlens, max_seqlen_in_batch, used_seqlens_sum)
      - unpadded: (total_nnz, ...) where total_nnz = sum(attention_mask)
      - indices: 1D LongTensor of flat indices into (B*S) with mask==1
      - cu_seqlens: LongTensor shape (B+1,) cumulative seqlens, dtype int32
      - max_seqlen_in_batch: int, max of seqlen per batch
      - used_seqlens_sum: int, sum of seqlen per batch (= total_nnz)
    """
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = int(seqlens_in_batch.max().item()) if seqlens_in_batch.numel() > 0 else 0
    cu_seqlens = torch.nn.functional.pad(
        torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
    )
    used_seqlens_sum = int(seqlens_in_batch.sum().item())

    flat = hidden_states.reshape(-1, *hidden_states.shape[2:]) if hidden_states.dim() >= 2 else hidden_states
    unpadded = flat[indices]
    return unpadded, indices, cu_seqlens, max_seqlen_in_batch, used_seqlens_sum


def pad_input(
    hidden_states: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int
) -> torch.Tensor:
    """Inverse of unpad_input. Takes (total_tokens, ...) back to (B, S, ...)."""
    trailing = hidden_states.shape[1:]
    out = hidden_states.new_zeros((batch * seqlen, *trailing))
    out[indices] = hidden_states
    return out.view(batch, seqlen, *trailing)
