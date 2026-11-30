#!/bin/bash
set -e
export MAX_PIXELS=501760
export CUDA_VISIBLE_DEVICES=0,1,2
export NPROC_PER_NODE=3
export MASTER_PORT=29512

/data/jinhao/envs/cv_vlm/bin/swift sft \
  --model /data/jinhao/models/Qwen2.5-VL-3B-Instruct \
  --train_type lora \
  --dataset /data/jinhao/projects/project1_industrial_vlm/data/train.jsonl \
  --val_dataset /data/jinhao/projects/project1_industrial_vlm/data/val.jsonl \
  --torch_dtype float16 \
  --fp16 true \
  --bf16 false \
  --attn_impl sdpa \
  --lora_rank 16 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner false \
  --gradient_checkpointing true \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --num_train_epochs 3 \
  --eval_steps 100 \
  --save_steps 100 \
  --save_total_limit 1 \
  --logging_steps 10 \
  --seed 42 \
  --deepspeed /data/jinhao/cv_vlm_2080ti_setup/ds_zero2_2080ti_fp16.json \
  --output_dir /data/jinhao/projects/project1_industrial_vlm/output/exp2_unfreeze_aligner
