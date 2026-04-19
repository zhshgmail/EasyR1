#!/bin/bash
# NPU-BUG-003 probe — V2.2 config but with use_torch_compile=TRUE.
# Goal: see whether CANN 8.5.1 + triton-ascend 3.2.0 on the 8.5.2 drill
# image still trips the inductor shape-sensitive crash on
# log_probs_from_logits that we worked around with use_torch_compile=false
# on the 8.5.0 image.
#
# Only run inside the drill image (easyr1-npu-852:drill). On the 8.5.0
# image this would just reproduce the known NPU-BUG-003 crash — no point.
#
# If this passes: NPU-BUG-003 can be marked "resolved in CANN 8.5.1" in
# npu-patterns.md and V2.x future runs can drop the workaround.
# If this fails: confirm the workaround is still needed; record the
# failure signature (NPU-BUG-003 entry should gain a "status on 8.5.2"
# line so we know whether to keep probing).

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
    worker.actor.use_torch_compile=true \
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
    trainer.n_gpus_per_node=4 \
    trainer.val_before_train=false \
    trainer.val_freq=-1 \
    trainer.save_freq=-1 \
    trainer.save_checkpoint_path=/tmp/z00637938/easyr1_smoke_ckpt_bug003_probe \
    trainer.project_name=easyr1-npu-smoke \
    trainer.experiment_name=bug003_probe_torchcompile_on_852
