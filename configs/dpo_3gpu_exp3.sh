#!/bin/bash
set -e
ADAPTER_DIR=$1
if [ -z "$ADAPTER_DIR" ]; then
  echo "Usage: bash dpo_3gpu_exp3.sh <best_sft_adapter_checkpoint>"
  exit 1
fi

export MAX_PIXELS=501760
export CUDA_VISIBLE_DEVICES=0,1,2
export NPROC_PER_NODE=3
export MASTER_PORT=29513

/data/jinhao/envs/cv_vlm/bin/swift rlhf \
  --rlhf_type dpo \
  --model /data/jinhao/models/Qwen2.5-VL-3B-Instruct \
  --adapters "$ADAPTER_DIR" \
  --tuner_type lora \
  --dataset /data/jinhao/projects/project1_industrial_vlm/data/dpo_train.jsonl \
  --torch_dtype float16 \
  --fp16 true \
  --bf16 false \
  --attn_impl sdpa \
  --beta 0.1 \
  --freeze_vit true \
  --freeze_aligner false \
  --gradient_checkpointing true \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-6 \
  --num_train_epochs 2 \
  --save_steps 50 \
  --save_total_limit 1 \
  --logging_steps 5 \
  --seed 42 \
  --deepspeed /data/jinhao/projects/project1_industrial_vlm/configs/ds_zero2_2080ti_fp16_stable.json \
  --output_dir /data/jinhao/projects/project1_industrial_vlm/output/exp3_sft_dpo
