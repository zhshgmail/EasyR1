# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Pure-torch fallbacks for flash_attn.bert_padding helpers used in verl.

flash_attn is a CUDA-only package — it does not install on NPU. Callsites
that previously did ``from flash_attn.bert_padding import pad_input,
unpad_input, index_first_axis`` route through this module on NPU instead.

Semantics mirror ``flash_attn.bert_padding`` 2.6+ signatures:

- ``unpad_input(hidden_states, attention_mask)`` returns
  ``(unpadded, indices, cu_seqlens, max_seqlen_in_batch, seqused)`` — a
  tuple long enough that callers can splat ``*_`` on the trailing items.
- ``pad_input(hidden_states, indices, batch, seqlen)`` returns a padded
  ``(batch, seqlen, ...)`` tensor.
- ``index_first_axis(tensor, indices)`` selects indexed rows along axis 0.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def index_first_axis(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Select rows along the first axis.

    flash_attn's version uses a fused CUDA kernel that flattens trailing dims;
    the pure-torch equivalent is just advanced indexing.
    """
    return tensor[indices]


def unpad_input(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Flatten ``(B, S, ...)`` to ``(total_tokens, ...)`` using the attention mask.

    Returns a 5-tuple for compatibility with recent flash_attn versions:
    (unpadded_hidden, indices, cu_seqlens, max_seqlen_in_batch, seqused).
    """
    # (B, S) bool/int mask -> flat indices of valid tokens
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = int(seqlens_in_batch.max().item()) if seqlens_in_batch.numel() > 0 else 0
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))

    # Flatten (B, S, ...) -> (B*S, ...) then index.
    flat_shape = (hidden_states.shape[0] * hidden_states.shape[1],) + tuple(hidden_states.shape[2:])
    flat = hidden_states.view(flat_shape)
    unpadded = flat[indices]
    return unpadded, indices, cu_seqlens, max_seqlen_in_batch, seqlens_in_batch


def pad_input(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    batch: int,
    seqlen: int,
) -> torch.Tensor:
    """Inverse of ``unpad_input``: scatter ``(total_tokens, ...)`` back to ``(B, S, ...)``."""
    trailing = tuple(hidden_states.shape[1:])
    out = hidden_states.new_zeros((batch * seqlen,) + trailing)
    out[indices] = hidden_states
    return out.view((batch, seqlen) + trailing)


def rearrange(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """Compat shim: flash_attn re-exports einops.rearrange. Defer to einops if
    available (it's in the v1 base image); else raise so callers fix the import.
    """
    try:
        from einops import rearrange as _rearrange
    except ImportError as exc:  # pragma: no cover - defensive
        raise ImportError(
            "einops is required for verl.utils.npu_flash_attn_utils.rearrange"
        ) from exc
    return _rearrange(tensor, *args, **kwargs)
