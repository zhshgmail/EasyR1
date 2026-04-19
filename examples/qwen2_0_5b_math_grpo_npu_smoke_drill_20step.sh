#!/bin/bash
# Transformers-upgrade drill — 20-step trajectory smoke.
#
# Purpose: confirm the 8.5.2 image (transformers 5.3 + vllm 0.18 +
# torch_npu 2.9 + CANN 8.5.1) stays numerically stable across a
# non-trivial training trajectory, not just at step 1. The 2-step drill
# that established V1.4 baseline equivalence is a necessary but not
# sufficient check.
#
# Identical to qwen2_0_5b_math_grpo_npu_smoke_v2_2_ulysses.sh except:
#   - trainer.max_steps=20 (was 2)
#   - experiment_name: drill_20step_qwen2_0_5b_math_padfree_ulysses
#   - checkpoint path isolated so it doesn't collide with the V2.2 run
#
# Keeps use_torch_compile=false: NPU-BUG-003 probe confirmed the
# workaround is still required on CANN 8.5.1 (inductor runs but returns
# corrupted values at step 1 → vector-core exception at step 2).
#
# Expected signal:
#   - 20 steps finish without HCCL / vector-core / OOM error
#   - entropy_loss trajectory stays in a sensible band (0.5 - 2.0)
#   - grad_norm stays < 100 (baseline first few steps are 1-5 range)
#   - reward mean trends as expected for GRPO (noisy but not monotonically
#     zero — some prompts must get nonzero reward across 20 rollouts)

set -eux

MODEL_PATH=${MODEL_PATH:-/data/z00637938/models/Qwen2-0.5B-Instruct}

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=hiyouga/math12k@train \
    data.val_files=hiyouga/math12k@test \
    data.rollout_batch_size=8 \
    data.val_batch_size=8 \
    data.max_prompt_length=512 \
    data.max_response_length=256 \
    algorithm.disable_kl=true \
    algorithm.use_kl_loss=false \
    worker.actor.global_batch_size=8 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.padding_free=true \
    worker.actor.dynamic_batching=false \
    worker.actor.ulysses_size=2 \
    worker.actor.use_torch_compile=false \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.model.enable_gradient_checkpointing=true \
    worker.actor.fsdp.enable_full_shard=true \
    worker.actor.fsdp.enable_cpu_offload=false \
    worker.actor.fsdp.enable_rank0_init=true \
    worker.actor.offload.offload_params=false \
    worker.actor.offload.offload_optimizer=false \
    worker.rollout.n=2 \
    worker.rollout.tensor_parallel_size=1 \
    worker.rollout.gpu_memory_utilization=0.4 \
    worker.rollout.enforce_eager=true \
    worker.rollout.enable_chunked_prefill=false \
    worker.ref.fsdp.enable_full_shard=true \
    worker.ref.fsdp.enable_cpu_offload=true \
    worker.ref.offload.offload_params=true \
    trainer.total_epochs=1 \
    trainer.max_steps=20 \
    trainer.logger='["console"]' \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=4 \
    trainer.val_before_train=false \
    trainer.val_freq=-1 \
    trainer.save_freq=-1 \
    trainer.save_checkpoint_path=/tmp/z00637938/easyr1_smoke_ckpt_drill_20step \
    trainer.project_name=easyr1-npu-smoke \
    trainer.experiment_name=drill_20step_qwen2_0_5b_math_padfree_ulysses
