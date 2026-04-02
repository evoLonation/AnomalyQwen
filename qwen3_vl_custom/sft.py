# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
from typing import Any

from qwen_vl_finetune.qwenvl.data.data_processor import make_supervised_data_module
from qwen_vl_finetune.qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)

from transformers import (
    AutoTokenizer,
    Trainer,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)
from qwen3_vl_custom.configuration_qwen3_vl import Qwen3VLConfig as AnomalyQwen3VLConfig
from qwen3_vl_custom.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration as AnomalyQwen3VLForConditionalGeneration,
)
from qwen3_vl_custom.processing_qwen3_vl import (
    Qwen3VLProcessor as AnomalyQwen3VLProcessor,
)
from qwen_vl_finetune.qwenvl.train.trainer import (
    qwen3vl_forward,
    return_mask,
    replace_qwen2_vl_attention_class,
)

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def replace_qwen3_vl_custom_attention_class():
    import qwen3_vl_custom.modeling_qwen3_vl as custom_qwen3_vl

    custom_qwen3_vl.Qwen3VLTextAttention.forward = qwen3vl_forward
    custom_qwen3_vl.create_causal_mask = return_mask


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict() if trainer.model is not None else {}
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def _configure_trainable_params(model: Any, model_args, training_args) -> Any:

    if training_args.lora_enable:
        from peft import LoraConfig, TaskType, get_peft_model

        modules_to_save = []
        if model_args.tune_mm_mlp:
            modules_to_save.append("visual.merger")

        if model_args.tune_mm_vision:
            modules_to_save.append("visual")

        if model_args.tune_anomaly_expert:
            modules_to_save.append("anomaly_expert")
            modules_to_save.extend(
                [
                    "anomaly_experts." + str(idx)
                    for idx in model.config.vision_config.deepstack_visual_indexes
                ]
            )

        if model_args.tune_anomaly_mlp:
            modules_to_save.append("anomaly_mlp")
            modules_to_save.extend(
                [
                    "anomaly_mlps." + str(idx)
                    for idx in model.config.vision_config.deepstack_visual_indexes
                ]
            )

        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            lora_dropout=training_args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            modules_to_save=(modules_to_save or None),
        )
        return get_peft_model(model, lora_config)
    else:

        def set_trainable(module, flag=True):
            for param in module.parameters():
                param.requires_grad = flag

        set_trainable(model, False)
        if model_args.tune_mm_llm:
            set_trainable(model.model.language_model, True)
            model.lm_head.requires_grad = True

        if model_args.tune_mm_vision:
            set_trainable(model.model.visual, True)

        if model_args.tune_mm_mlp:
            set_trainable(model.model.visual.merger, True)

        if model_args.tune_anomaly_expert:
            set_trainable(model.model.anomaly_expert, True)
            set_trainable(model.model.anomaly_experts, True)

        if model_args.tune_anomaly_mlp:
            set_trainable(model.model.anomaly_mlp, True)
            set_trainable(model.model.anomaly_mlps, True)

        return model


def print_trainable_parameters(model):
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
    else:
        total = 0
        trainable = 0

        for _, param in model.named_parameters():
            count = param.numel()
            # With ZeRO-3, some params are initialized as empty tensors and real size is in ds_numel.
            if count == 0 and hasattr(param, "ds_numel"):
                count = param.ds_numel
            total += count
            if param.requires_grad:
                trainable += count

    names = []
    max_len = 100
    is_over = False
    for name, param in model.named_parameters():
        if param.requires_grad:
            if len(names) >= max_len:
                is_over = True
                break
            names.append(name)

    rank0_print(
        f"trainable params: {trainable} / {total} ({trainable / max(total, 1):.6f})"
    )
    rank0_print(f"trainable parameter names (first {max_len}):")
    rank0_print(f"{names}" + ("..." if is_over else ""))


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser([ModelArguments, DataArguments, TrainingArguments])  # type: ignore[arg-type]
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    model_load_path = model_args.model_name_or_path

    config = (
        AnomalyQwen3VLConfig if model_args.is_anomaly else Qwen3VLConfig
    ).from_pretrained(model_load_path)
    model = (
        AnomalyQwen3VLForConditionalGeneration
        if model_args.is_anomaly
        else Qwen3VLForConditionalGeneration
    ).from_pretrained(
        model_load_path,
        config=config,
        cache_dir=training_args.cache_dir,
        attn_implementation=attn_implementation,
        dtype=(torch.bfloat16 if training_args.bf16 else None),
    )
    data_args.model_type = "qwen3vl"

    print(
        f"the initialized model is {model_load_path} the class is {model.__class__.__name__}"
    )
    processor = (
        AnomalyQwen3VLProcessor if model_args.is_anomaly else Qwen3VLProcessor
    ).from_pretrained(
        model_load_path,
        **({"num_anomaly_tokens": config.anomaly_num_tokens} if model_args.is_anomaly else {}),  # type: ignore
    )

    if data_args.data_flatten or data_args.data_packing:
        if model_args.is_anomaly:
            replace_qwen3_vl_custom_attention_class()
        else:
            replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = AutoTokenizer.from_pretrained(
        model_load_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    model = _configure_trainable_params(model, model_args, training_args)
    if local_rank == 0:
        print_trainable_parameters(model)

    data_module = make_supervised_data_module(processor, data_args=data_args)
    trainer = Trainer(
        model=model, processing_class=tokenizer, args=training_args, **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)

    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
