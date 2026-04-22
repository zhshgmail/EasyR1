#!/bin/bash
# V1.4 smoke: 2-chip GRPO on Qwen2-0.5B-Instruct, padding_free=False, ulysses=1,
# 2 training steps. Baseline: step1 entropy_loss ≈ 0.991 (v1 image band
# [0.94, 1.04]).
#
# Called by scripts/smoke_validate.sh inside the easyr1-npu container.
#
# Config is aligned with ascend-port/examples/qwen2_0_5b_math_grpo_npu_smoke.sh
# per SMOKE_BASELINE.md "canonical config" — deviations shift entropy_loss
# numerics (EC-12).

set -x

NPU_USER="${NPU_USER:-z00637938}"
MODEL_PATH="${MODEL_PATH:-/data/${NPU_USER}/models/Qwen2-0.5B-Instruct}"

# NPU-ENV-002: NZ layout breaks RL rollout weight-sync; always disable for training.
export VLLM_ASCEND_ENABLE_NZ=0

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=hiyouga/math12k@train \
    data.val_files=hiyouga/math12k@test \
    data.rollout_batch_size=4 \
    data.val_batch_size=4 \
    data.max_prompt_length=512 \
    data.max_response_length=256 \
    algorithm.disable_kl=true \
    algorithm.use_kl_loss=false \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.global_batch_size=4 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.padding_free=false \
    worker.actor.dynamic_batching=false \
    worker.actor.ulysses_size=1 \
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
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=2 \
    trainer.total_epochs=1 \
    trainer.max_steps=2 \
    trainer.val_before_train=false \
    trainer.val_freq=-1 \
    trainer.save_freq=-1 \
    trainer.save_checkpoint_path=/tmp/${NPU_USER}/easyr1_smoke_ckpt/v14_smoke \
    trainer.logger=['console','file'] \
    trainer.project_name=easyr1-npu-smoke \
    trainer.experiment_name=v14_smoke
