#!/bin/bash

set -e

NPROC_PER_NODE=${NPROC_PER_NODE:-1}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}

deepspeed=./scripts/zero3.json
llm=${LLM_PATH:-"Qwen/Qwen3-VL-4B-Instruct"}
lr=${LR:-1e-5}
batch_size=${BATCH_SIZE:-8}
grad_accum_steps=${GRAD_ACCUM_STEPS:-2}

entry_file=qwenvl/train/train_qwen.py

# Pick one: all datasets or a subset.
datasets=${DATASETS:-"anomalyov_shapenet,anomalyov_bmad,anomalyov_mvtec,anomalyov_mvtec3d,anomalyov_real3d,anomalyov_webad"}
# datasets=${DATASETS:-"anomalyov_shapenet,anomalyov_bmad,anomalyov_real3d"}

run_name=${RUN_NAME:-"qwen3vl-4b-anomalyov-sft"}
output_dir=${OUTPUT_DIR:-"./output/${run_name}"}
args="
    --deepspeed ${deepspeed} \
    --model_name_or_path ${llm} \
    --dataset_use ${datasets} \
    --data_flatten True \
    --tune_mm_vision False \
    --tune_mm_mlp True \
    --tune_mm_llm True \
    --lora_enable True \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs 1 \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size $((batch_size*2)) \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 50176 \
    --min_pixels 784 \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps 1000 \
    --save_total_limit 2 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --report_to none"

torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args}
