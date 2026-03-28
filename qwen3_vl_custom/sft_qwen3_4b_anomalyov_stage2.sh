#!/bin/bash

set -e

NPROC_PER_NODE=${NPROC_PER_NODE:-1}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}

deepspeed=./qwen_vl_finetune/scripts/zero3.json
llm=${LLM_PATH:-"./output/qwen3vl-4b-anomalyov-stage1"}
lr=${LR:-7e-6}
batch_size=${BATCH_SIZE:-8}
grad_accum_steps=${GRAD_ACCUM_STEPS:-2}

# LoRA hyper-parameters for LLM in stage2.
lora_r=${LORA_R:-64}
lora_alpha=${LORA_ALPHA:-128}
lora_dropout=${LORA_DROPOUT:-0.05}

entry_module=qwen3_vl_custom.sft

# Complex anomaly datasets.
datasets=${DATASETS:-"anomalyov_shapenet,anomalyov_bmad,anomalyov_mvtec,anomalyov_mvtec3d,anomalyov_real3d,anomalyov_webad"}

# Optional simple QA datasets (comma-separated names in data/__init__.py).
simple_datasets=${SIMPLE_DATASETS:-"simple_mvtecad,simple_realiad"}

complex_dropout=${COMPLEX_DROPOUT:-0.1}
simple_dropout=${SIMPLE_DROPOUT:-0.4}

run_name=${RUN_NAME:-"qwen3vl-4b-anomalyov-stage2"}
output_dir=${OUTPUT_DIR:-"./output/${run_name}"}

args="
    --deepspeed ${deepspeed} \
    --model_name_or_path ${llm} \
    --tune_mm_llm True \
    --tune_mm_mlp True \
    --tune_anomaly_expert True \
    --tune_anomaly_mlp True \
    --lora_enable True \
    --dataset_use ${datasets} \
    --simple_dataset_use ${simple_datasets} \
    --enable_vision_dropout True \
    --complex_dropout ${complex_dropout} \
    --simple_dropout ${simple_dropout} \
    --data_flatten True \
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
    --warmup_ratio 0.08 \
    --max_grad_norm 0.5 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --model_max_length 8192 \
    --gradient_checkpointing False \
    --dataloader_num_workers 4 \
    --lora_r ${lora_r} \
    --lora_alpha ${lora_alpha} \
    --lora_dropout ${lora_dropout} \
    --run_name ${run_name} \
    --report_to none"

torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         --module ${entry_module} ${args}
