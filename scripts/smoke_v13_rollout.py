#!/usr/bin/env python3
"""V1.3 rollout smoke — confirm vllm_ascend can serve a 0.5B model on 1 chip.

Called by smoke_validate.sh --rung V1.3. PASS marker: "V1.3 ROLLOUT SMOKE PASSED".

This uses vllm directly (not via verl's rollout wrapper) to isolate the
vllm_ascend + torch_npu stack. It does NOT exercise FSDP / Ray / sharding.
"""

from __future__ import annotations

import os
import sys


def main() -> int:
    # NZ tensor layout off — required for RL scenarios (NPU-ENV-002). Set
    # before vllm imports anything.
    os.environ.setdefault("VLLM_ASCEND_ENABLE_NZ", "0")
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARN")

    try:
        from verl.utils.device import is_npu_available
    except Exception as exc:  # pragma: no cover - image misconfigured
        print(f"FAIL: cannot import verl.utils.device: {exc}")
        return 1

    if not is_npu_available():
        print("FAIL: is_npu_available() returned False")
        return 1

    # Pick a tiny model already in /data/$NPU_USER/models. Fall back to HF hub.
    model_path = os.environ.get(
        "SMOKE_MODEL_PATH",
        f"/data/{os.environ.get('NPU_USER', 'z00637938')}/models/Qwen2-0.5B-Instruct",
    )
    if not os.path.isdir(model_path):
        # Fallback to a HF repo id — will download on first run. The rung is
        # expected to pre-populate /data/$NPU_USER/models.
        model_path = "Qwen/Qwen2-0.5B-Instruct"

    print(f"[1/3] loading model: {model_path}")
    try:
        from vllm import LLM, SamplingParams
    except Exception as exc:
        print(f"FAIL: cannot import vllm: {exc}")
        return 1

    try:
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.4,
            enforce_eager=True,
            enable_chunked_prefill=False,
            max_model_len=512,
        )
    except Exception as exc:
        print(f"FAIL: LLM(...) construction error: {exc}")
        return 1
    print("[2/3] vllm engine initialized")

    prompts = [
        "Hello, my name is",
        "The capital of France is",
        "2 + 2 equals",
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=8)
    try:
        outputs = llm.generate(prompts, sp)
    except Exception as exc:
        print(f"FAIL: generate error: {exc}")
        return 1

    bad = 0
    for out in outputs:
        text = out.outputs[0].text if out.outputs else ""
        if not text.strip():
            bad += 1
        print(f"  > prompt: {out.prompt!r} -> {text!r}")
    if bad > 0:
        print(f"FAIL: {bad}/{len(outputs)} outputs empty")
        return 1
    print("[3/3] 3 prompts each produced non-empty output")

    print("V1.3 ROLLOUT SMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
