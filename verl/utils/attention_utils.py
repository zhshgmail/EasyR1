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
"""Dispatching facade over flash_attn.bert_padding (CUDA) vs. pure-torch
npu_flash_attn_utils (NPU).

Downstream code imports `pad_input`, `unpad_input`, `index_first_axis`,
`rearrange` from this module and the backend is selected at import time.
"""

from einops import rearrange  # noqa: F401  (re-exported for backward-compat callers)

from .device import is_npu_available


if is_npu_available():
    from .npu_flash_attn_utils import (
        index_first_axis,
        pad_input,
        unpad_input,
    )
else:  # CUDA / unspecified
    try:
        from flash_attn.bert_padding import (
            index_first_axis,
            pad_input,
            unpad_input,
        )
    except ImportError:
        # flash_attn missing even on CUDA path (e.g. CPU-only dev env).
        # Fall back to pure-torch helpers; slower but functionally correct.
        from .npu_flash_attn_utils import (
            index_first_axis,
            pad_input,
            unpad_input,
        )


__all__ = ["index_first_axis", "pad_input", "unpad_input", "rearrange"]
