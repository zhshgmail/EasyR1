#!/bin/bash
# V1.4 GRPO smoke — 2-chip, padding_free=False, ulysses=1.
# Canonical config reference: SMOKE_BASELINE.md §"Reference smoke config for V1.4".
# Baseline: step-1 entropy_loss = 0.991 on v1 image (band [0.94, 1.04]).
#
# Writes metrics to checkpoints/easy_r1/v14_smoke/experiment_log.jsonl via
# EasyR1's FileLogger (EC-11).

set -euo pipefail

cd /opt/easyr1

# NPU-ENV-002: NZ layout breaks RL rollout weight-sync.
export VLLM_ASCEND_ENABLE_NZ=0
export VLLM_LOGGING_LEVEL=WARN
export TOKENIZERS_PARALLELISM=true
# NPU-BUG-002 belt-and-suspenders: stop Ray from wiping ASCEND_RT_VISIBLE_DEVICES.
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

MODEL_PATH="${SMOKE_MODEL_PATH:-/data/${NPU_USER:-z00637938}/models/Qwen2-0.5B-Instruct}"
DATA_TRAIN="${SMOKE_DATA_TRAIN:-hiyouga/math12k@train}"
DATA_VAL="${SMOKE_DATA_VAL:-hiyouga/math12k@test}"
# Start each smoke run from a clean slate. Without this the logger + checkpoint
# manager pick up a prior round's global_step_2 and skip training entirely.
rm -rf /opt/easyr1/checkpoints/easy_r1/v14_smoke

# Canonical V1.4 config (EC-12): disable_kl=true + use_kl_loss=false is the
# single biggest driver of the 0.991 baseline. Keep every other pin pinned.
python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files="${DATA_TRAIN}" \
    data.val_files="${DATA_VAL}" \
    data.max_prompt_length=512 \
    data.max_response_length=256 \
    data.rollout_batch_size=4 \
    data.val_batch_size=4 \
    data.filter_overlong_prompts=false \
    algorithm.disable_kl=true \
    algorithm.use_kl_loss=false \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.actor.global_batch_size=4 \
    worker.actor.use_torch_compile=false \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=2 \
    worker.actor.padding_free=false \
    worker.actor.ulysses_size=1 \
    worker.actor.model.enable_gradient_checkpointing=true \
    worker.actor.optim.strategy=adamw \
    worker.actor.optim.lr=1.0e-6 \
    worker.actor.fsdp.enable_full_shard=true \
    worker.actor.fsdp.enable_cpu_offload=false \
    worker.actor.fsdp.enable_rank0_init=true \
    worker.actor.offload.offload_params=true \
    worker.actor.offload.offload_optimizer=true \
    worker.rollout.n=2 \
    worker.rollout.temperature=1.0 \
    worker.rollout.top_p=1.0 \
    worker.rollout.gpu_memory_utilization=0.4 \
    worker.rollout.enforce_eager=true \
    worker.rollout.enable_chunked_prefill=false \
    worker.rollout.tensor_parallel_size=1 \
    worker.ref.fsdp.enable_cpu_offload=true \
    worker.ref.fsdp.enable_rank0_init=true \
    worker.ref.offload.offload_params=true \
    trainer.total_epochs=1 \
    trainer.max_steps=2 \
    trainer.project_name=easy_r1 \
    trainer.experiment_name=v14_smoke \
    trainer.logger='["console","file"]' \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=2 \
    trainer.val_freq=-1 \
    trainer.val_before_train=false \
    trainer.save_freq=-1 \
    trainer.save_model_only=true \
    trainer.save_checkpoint_path=/opt/easyr1/checkpoints/easy_r1/v14_smoke \
    trainer.find_last_checkpoint=false
