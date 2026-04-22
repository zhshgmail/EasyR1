# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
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
    """Device-type string for torch.device, init_device_mesh, device_map."""
    return "npu" if is_npu_available() else "cuda"


def get_device_module():
    """torch.npu or torch.cuda — owns RNG, memory, cache ops."""
    import torch

    return torch.npu if is_npu_available() else torch.cuda


@lru_cache(maxsize=1)
def get_visible_devices_env() -> str:
    return "ASCEND_RT_VISIBLE_DEVICES" if is_npu_available() else "CUDA_VISIBLE_DEVICES"


@lru_cache(maxsize=1)
def get_dist_backend() -> str:
    return "hccl" if is_npu_available() else "nccl"


@lru_cache(maxsize=1)
def get_default_attn_implementation() -> str:
    """HF ``attn_implementation`` name for the active accelerator.

    On both CUDA and NPU we keep ``flash_attention_2``. For NPU, the EasyR1
    ulysses monkey-patch registers ``ALL_ATTENTION_FUNCTIONS["flash_attention_2"]``
    with an NPU-aware forward that calls ``npu_flash_attn_*`` under the hood,
    so the name is the right discriminator. Using ``sdpa`` on NPU picks a
    different kernel path with different numerics.
    """
    return "flash_attention_2"


@lru_cache(maxsize=1)
def get_ray_resource_name() -> str:
    """Ray's ``num_gpus`` sugar only covers CUDA. For NPU use
    ``resources={"NPU": n}``; ``available_resources()`` returns NPUs under "NPU".
    """
    return "NPU" if is_npu_available() else "GPU"
