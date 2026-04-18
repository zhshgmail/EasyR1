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

"""Device-neutral attention-helper façade.

Dispatches to flash_attn.bert_padding on CUDA, or to our vendored pure-torch
implementation on NPU. Consumers (dp_actor.py, dp_critic.py, etc.) import
from this module instead of flash_attn directly, so import-time failures
do not leak the flash-attn dependency into the NPU path.

Mirrors the pattern in veRL's own attention_utils.py.
"""

from typing import Callable


_index_first_axis: Callable = None
_pad_input: Callable = None
_rearrange: Callable = None
_unpad_input: Callable = None


def _get_attention_functions() -> tuple[Callable, Callable, Callable, Callable]:
    from .device import is_npu_available

    global _index_first_axis, _pad_input, _rearrange, _unpad_input

    if _index_first_axis is not None:
        return _index_first_axis, _pad_input, _rearrange, _unpad_input

    if is_npu_available():
        from .npu_flash_attn_utils import index_first_axis, pad_input, rearrange, unpad_input
    else:
        from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input

    _index_first_axis, _pad_input, _rearrange, _unpad_input = index_first_axis, pad_input, rearrange, unpad_input
    return _index_first_axis, _pad_input, _rearrange, _unpad_input


def index_first_axis(*args, **kwargs):
    func, *_ = _get_attention_functions()
    return func(*args, **kwargs)


def pad_input(*args, **kwargs):
    _, func, *_ = _get_attention_functions()
    return func(*args, **kwargs)


def rearrange(*args, **kwargs):
    *_, func, _ = _get_attention_functions()
    return func(*args, **kwargs)


def unpad_input(*args, **kwargs):
    *_, func = _get_attention_functions()
    return func(*args, **kwargs)


__all__ = ["index_first_axis", "pad_input", "rearrange", "unpad_input"]
