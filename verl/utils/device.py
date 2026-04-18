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

"""Device-accessor helpers so the same code path works on CUDA and Ascend NPU.

Detection is done once at import time. The result is cached so every call
site sees a consistent answer without re-probing torch_npu.
"""

from functools import lru_cache


@lru_cache(maxsize=1)
def is_npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
        import torch

        return torch.npu.is_available()
    except (ImportError, AttributeError):
        return False


@lru_cache(maxsize=1)
def get_device_name() -> str:
    """Device-type string suitable for torch.device, init_device_mesh, device_map."""
    return "npu" if is_npu_available() else "cuda"


def get_device_module():
    """Return torch.npu or torch.cuda — the module that owns RNG, memory, cache ops."""
    import torch

    return torch.npu if is_npu_available() else torch.cuda


@lru_cache(maxsize=1)
def get_visible_devices_env() -> str:
    return "ASCEND_RT_VISIBLE_DEVICES" if is_npu_available() else "CUDA_VISIBLE_DEVICES"


@lru_cache(maxsize=1)
def get_dist_backend() -> str:
    """torch.distributed backend name matching the active accelerator."""
    return "hccl" if is_npu_available() else "nccl"


@lru_cache(maxsize=1)
def get_default_attn_implementation() -> str:
    """HuggingFace `attn_implementation` name for the active accelerator.

    On NPU, flash-attn's CUDA kernels are unavailable, so we default to SDPA
    (torch.nn.functional.scaled_dot_product_attention), which torch_npu
    dispatches to NPU kernels. On CUDA, keep flash_attention_2.
    """
    return "sdpa" if is_npu_available() else "flash_attention_2"


@lru_cache(maxsize=1)
def get_ray_resource_name() -> str:
    """Ray treats CUDA GPUs as the builtin "GPU" resource with `num_gpus`
    sugar. NPUs don't get that sugar — Ray has to be told about them via
    the `resources={"NPU": n}` option, and `available_resources()` returns
    them under the "NPU" key. Use this helper everywhere we talk to Ray
    about accelerator counts.
    """
    return "NPU" if is_npu_available() else "GPU"
