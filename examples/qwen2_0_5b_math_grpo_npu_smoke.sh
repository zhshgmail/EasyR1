#!/bin/bash
# V1.4 smoke test: 2-chip GRPO, 2 steps, small model, Qwen2-0.5B-Instruct
# Expected: step 1 entropy_loss in [0.94, 1.04] (0.991 ± 5%)

set -x

export ASCEND_DEVICE_ID=0  # Will be overridden by run-npu-container.sh
export ASCEND_RT_VISIBLE_DEVICES="0,1"  # 2 chips
export VLLM_ASCEND_ENABLE_NZ=0

# Small model configuration for testing
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2-0.5B-Instruct}

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.model.path=${MODEL_PATH} \
    worker.actor.fsdp.fsdp_size=1 \
    worker.actor.fsdp.tensor_parallel_size=2 \
    worker.actor.fsdp.ulysses_size=1 \
    worker.critic.fsdp.fsdp_size=1 \
    worker.critic.fsdp.tensor_parallel_size=2 \
    worker.critic.fsdp.ulysses_size=1 \
    worker.rollout.log_all_prompts=false \
    worker.rollout.tensor_parallel_size=2 \
    worker.rollout.n_sample_per_prompt=4 \
    trainer.n_gpus=2 \
    trainer.max_epochs=1 \
    trainer.max_steps=2 \
    trainer.eval_interval=1 \
    trainer.save_interval=100 \
    trainer.log_interval=1 \
    trainer.default_hdfs_dir=/tmp/verl_ckpt \
    actor.fsdp_config.param_offload=false \
    actor.fsdp_config.optimizer_offload=false \
    data.num_workers=0 \
    data.batch_size=2
