#!/bin/bash
# V1.4 NPU training smoke: 2 steps of GRPO on Qwen2-0.5B-Instruct + math12k.
# Overrides examples/config.yaml for v1 NPU scope:
#   - padding_free=false (NPU varlen attention isn't ready in v1; see design.md 1.4)
#   - ulysses_size=1, tensor_parallel_size=1 (single-node, no SP)
#   - tiny batch sizes so 2 steps actually complete on 2 chips (1 A3 card)
#   - val_before_train=false, val_freq=-1 (skip validation to keep smoke fast)
#   - max_steps=2, save_freq=-1 (don't checkpoint during smoke)
#   - dynamic_batching=false (pairs poorly with padding_free=false and tiny batches)
#
# Run from the EasyR1 repo root via run-npu-container.sh; e.g.
#   bash repo/scripts/run-npu-container.sh --chips 0,1 -- \
#       bash /opt/easyr1/examples/qwen2_0_5b_math_grpo_npu_smoke.sh
#
# Expected: ~2 rollout batches generated, ~2 actor+ref forward passes,
# ~2 optimizer steps. No checkpoint writes.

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
    worker.actor.padding_free=false \
    worker.actor.dynamic_batching=false \
    worker.actor.ulysses_size=1 \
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
    trainer.save_checkpoint_path=/tmp/z00637938/easyr1_smoke_ckpt \
    trainer.project_name=easyr1-npu-smoke \
    trainer.experiment_name=v1_4_qwen2_0_5b_math_smoke
