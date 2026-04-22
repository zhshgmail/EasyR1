#!/bin/bash
# V1.5 smoke test: 4-chip GRPO, 2 steps, HCCL enabled

set -x

export ASCEND_DEVICE_ID=0
export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3"  # 4 chips
export VLLM_ASCEND_ENABLE_NZ=0

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2-0.5B-Instruct}

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.model.path=${MODEL_PATH} \
    worker.actor.fsdp.fsdp_size=1 \
    worker.actor.fsdp.tensor_parallel_size=4 \
    worker.actor.fsdp.ulysses_size=1 \
    worker.critic.fsdp.fsdp_size=1 \
    worker.critic.fsdp.tensor_parallel_size=4 \
    worker.critic.fsdp.ulysses_size=1 \
    worker.rollout.log_all_prompts=false \
    worker.rollout.tensor_parallel_size=4 \
    worker.rollout.n_sample_per_prompt=4 \
    trainer.n_gpus=4 \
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
