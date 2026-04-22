# Device utility module for NPU/CUDA compatibility in EasyR1

import logging
import os
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def is_npu_available() -> bool:
    """Check if Ascend NPU is available.
    
    Returns:
        bool: True if NPU is available, False otherwise.
    """
    try:
        if not hasattr(torch, "npu"):
            return False
        return torch.npu.is_available()
    except Exception:
        return False


def get_device_module():
    """Get the device module (torch.cuda or torch.npu) based on available hardware.
    
    Returns:
        module: torch.cuda if CUDA available, torch.npu if NPU available, else torch.cuda (default)
    """
    if is_npu_available():
        return torch.npu
    return torch.cuda


def get_device_name() -> str:
    """Get the device name string for torch.device().
    
    Returns:
        str: "npu" if NPU available, "cuda" otherwise
    """
    if is_npu_available():
        return "npu"
    return "cuda"


def get_dist_backend() -> str:
    """Get the distributed communication backend.
    
    Returns:
        str: "hccl" if NPU available, "nccl" otherwise
    """
    if is_npu_available():
        return "hccl"
    return "nccl"


def get_visible_devices_env() -> str:
    """Get the environment variable name for visible device selection.
    
    Returns:
        str: "ASCEND_RT_VISIBLE_DEVICES" if NPU available, "CUDA_VISIBLE_DEVICES" otherwise
    """
    if is_npu_available():
        return "ASCEND_RT_VISIBLE_DEVICES"
    return "CUDA_VISIBLE_DEVICES"


def get_default_attn_implementation() -> str:
    """Get the default attention implementation.
    
    Returns:
        str: "sdpa" if NPU available (NPU flash attention not yet available), 
             "flash_attention_2" otherwise
    """
    if is_npu_available():
        return "sdpa"
    return "flash_attention_2"
