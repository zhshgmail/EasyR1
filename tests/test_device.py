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

"""x86-runnable tests for the cuda/npu device dispatch helpers. These run on
any host, NPU or GPU or neither, because we mock is_npu_available()."""

from unittest.mock import patch

from verl.utils import device


def _reset_caches():
    for fn in (
        device.is_npu_available,
        device.get_device_name,
        device.get_visible_devices_env,
        device.get_dist_backend,
        device.get_default_attn_implementation,
    ):
        fn.cache_clear()


def test_defaults_on_cuda_host():
    """When torch_npu isn't importable, every accessor should resolve to CUDA."""
    _reset_caches()
    with patch.object(device, "is_npu_available", return_value=False):
        device.get_device_name.cache_clear()
        device.get_visible_devices_env.cache_clear()
        device.get_dist_backend.cache_clear()
        device.get_default_attn_implementation.cache_clear()

        assert device.get_device_name() == "cuda"
        assert device.get_visible_devices_env() == "CUDA_VISIBLE_DEVICES"
        assert device.get_dist_backend() == "nccl"
        assert device.get_default_attn_implementation() == "flash_attention_2"


def test_defaults_on_npu_host():
    """Mock is_npu_available() to True; every accessor should pick the NPU variant."""
    _reset_caches()
    with patch.object(device, "is_npu_available", return_value=True):
        device.get_device_name.cache_clear()
        device.get_visible_devices_env.cache_clear()
        device.get_dist_backend.cache_clear()
        device.get_default_attn_implementation.cache_clear()

        assert device.get_device_name() == "npu"
        assert device.get_visible_devices_env() == "ASCEND_RT_VISIBLE_DEVICES"
        assert device.get_dist_backend() == "hccl"
        assert device.get_default_attn_implementation() == "sdpa"
