#!/bin/bash
# V2.1 NPU training smoke — padding_free=True on 2 chips.
# (v2 milestone = padding_free/ulysses on NPU; .1 = smoke-ladder single-card.)
#
# Difference from V1.4 (the padding_free=False v1 baseline):
#   - worker.actor.padding_free=true  (was false)
#   - worker.actor.use_torch_compile=false  (NPU-BUG-003 workaround)
# Everything else identical.
#
# Validates NPU-CP-007: transformers.integrations.npu_flash_attention
# substitutes for flash-attn on NPU, so padding_free + ulysses_patch
# work without the CUDA flash-attn package.

set -eux

MODEL_PATH=${MODEL_PATH:-/data/z00637938/models/Qwen2-0.5B-Instruct}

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
    worker.actor.global_batch_size=4 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.padding_free=true \
    worker.actor.dynamic_batching=false \
    worker.actor.ulysses_size=1 \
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
    trainer.max_steps=2 \
    trainer.logger='["console"]' \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=2 \
    trainer.val_before_train=false \
    trainer.val_freq=-1 \
    trainer.save_freq=-1 \
    trainer.save_checkpoint_path=/tmp/z00637938/easyr1_smoke_ckpt_padfree \
    trainer.project_name=easyr1-npu-smoke \
    trainer.experiment_name=v2_1_qwen2_0_5b_math_padfree
