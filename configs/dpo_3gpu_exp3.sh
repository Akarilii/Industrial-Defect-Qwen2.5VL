#!/bin/bash
set -e
ADAPTER_DIR=$1
if [ -z "$ADAPTER_DIR" ]; then
  echo "Usage: bash dpo_3gpu_exp3.sh <best_sft_adapter_checkpoint>"
  exit 1
fi

export MAX_PIXELS=153664
export IMAGE_MAX_TOKEN_NUM=196
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2
export NPROC_PER_NODE=3
export MASTER_PORT=29513

/data/jinhao/envs/cv_vlm/bin/swift rlhf \
  --rlhf_type dpo \
  --model /data/jinhao/models/Qwen2.5-VL-3B-Instruct \
  --adapters "$ADAPTER_DIR" \
  --tuner_type lora \
  --quant_bits 4 \
  --bnb_4bit_quant_type nf4 \
  --bnb_4bit_compute_dtype float16 \
  --dataset /data/jinhao/projects/project1_industrial_vlm/data/dpo_train.jsonl \
  --split_dataset_ratio 0.0 \
  --torch_dtype float16 \
  --fp16 true \
  --bf16 false \
  --attn_impl sdpa \
  --beta 0.1 \
  --freeze_vit true \
  --freeze_aligner true \
  --gradient_checkpointing true \
  --ddp_find_unused_parameters false \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-6 \
  --optim paged_adamw_8bit \
  --warmup_ratio 0.05 \
  --max_grad_norm 1.0 \
  --num_train_epochs 2 \
  --save_steps 50 \
  --save_total_limit 1 \
  --logging_steps 5 \
  --seed 42 \
  --output_dir /data/jinhao/projects/project1_industrial_vlm/output/exp3_sft_dpo
