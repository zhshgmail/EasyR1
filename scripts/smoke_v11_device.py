#!/usr/bin/env python3
"""V1.1 device smoke — confirm torch_npu can enumerate and transact with the chip.

Called by smoke_validate.sh --rung V1.1. PASS marker: "ALL SMOKE CHECKS PASSED".

This is purely a "can we see the NPU" test. No training, no distributed setup.
"""

from __future__ import annotations

import sys


def main() -> int:
    # is_npu_available() is the canonical gate — it imports torch_npu and checks
    # torch.npu.is_available() under lru_cache.
    try:
        from verl.utils.device import (
            get_device_module,
            get_device_name,
            is_npu_available,
        )
    except Exception as exc:  # pragma: no cover - image misconfigured
        print(f"FAIL: cannot import verl.utils.device: {exc}")
        return 1

    if not is_npu_available():
        print("FAIL: is_npu_available() returned False. Check torch_npu install + chip passthrough.")
        return 1
    print("[1/4] is_npu_available() == True")

    device_module = get_device_module()
    count = device_module.device_count()
    if count <= 0:
        print(f"FAIL: device_count() == {count}")
        return 1
    print(f"[2/4] device_count() == {count}")

    # Allocate a small tensor on the NPU, round-trip to CPU.
    import torch

    try:
        t = torch.arange(8, dtype=torch.float32, device=torch.device(get_device_name(), 0))
        t2 = (t + 1.0).cpu().tolist()
    except Exception as exc:
        print(f"FAIL: tensor round-trip error: {exc}")
        return 1
    if t2 != list(range(1, 9)):
        print(f"FAIL: tensor content unexpected: {t2}")
        return 1
    print("[3/4] tensor allocate + add + cpu round-trip OK")

    # Report a human-readable device name if possible.
    try:
        name = device_module.get_device_name(0)
    except Exception:
        name = "<unknown>"
    print(f"[4/4] device 0 name: {name}")

    print("ALL SMOKE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
