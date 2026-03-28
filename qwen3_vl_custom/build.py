from pathlib import Path
import json
from PIL import Image

import torch
import typer
from transformers.models.auto.tokenization_auto import AutoTokenizer

from qwen3_vl_custom.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from qwen3_vl_custom.configuration_qwen3_vl import Qwen3VLConfig
from qwen3_vl_custom.processing_qwen3_vl import Qwen3VLProcessor
from qwen3_vl_custom.anomaly_expert import load_expert_layer_map


def _read_total_state(task_dir: Path) -> dict:
    total_state_file = task_dir / "total_state.json"
    if not total_state_file.exists():
        raise FileNotFoundError(f"total_state.json not found under: {task_dir}")
    return json.loads(total_state_file.read_text(encoding="utf-8"))


def _resolve_epoch(total_state: dict, epoch: int) -> int:
    if epoch >= 0:
        return epoch
    trained_epoch = int(total_state.get("trained_epoch", -1))
    if trained_epoch < 0:
        raise ValueError("invalid trained_epoch in total_state")
    return trained_epoch


def _set_trainable_scope(model: Qwen3VLForConditionalGeneration, scope: str):
    for p in model.parameters():
        p.requires_grad = False

    if scope == "full":
        for p in model.parameters():
            p.requires_grad = True
        return

    if scope == "anomaly_only":
        if hasattr(model.model, "anomaly_expert"):
            for p in model.model.anomaly_expert.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_mlp"):
            for p in model.model.anomaly_mlp.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_experts"):
            for p in model.model.anomaly_experts.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_mlps"):
            for p in model.model.anomaly_mlps.parameters():
                p.requires_grad = True
        return

    if scope == "vision_anomaly":
        for p in model.model.visual.parameters():
            p.requires_grad = True
        if hasattr(model.model, "anomaly_expert"):
            for p in model.model.anomaly_expert.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_mlp"):
            for p in model.model.anomaly_mlp.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_experts"):
            for p in model.model.anomaly_experts.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_mlps"):
            for p in model.model.anomaly_mlps.parameters():
                p.requires_grad = True
        return

    if scope == "llm_anomaly":
        for p in model.model.language_model.parameters():
            p.requires_grad = True
        if hasattr(model.model, "anomaly_expert"):
            for p in model.model.anomaly_expert.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_mlp"):
            for p in model.model.anomaly_mlp.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_experts"):
            for p in model.model.anomaly_experts.parameters():
                p.requires_grad = True
        if hasattr(model.model, "anomaly_mlps"):
            for p in model.model.anomaly_mlps.parameters():
                p.requires_grad = True
        return

    raise ValueError(f"unknown trainable scope: {scope}")


def _collect_trainable_stats(model: Qwen3VLForConditionalGeneration) -> dict:
    total = 0
    trainable = 0
    for p in model.parameters():
        numel = p.numel()
        total += numel
        if p.requires_grad:
            trainable += numel
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_ratio": float(trainable / max(total, 1)),
    }


def build_model(
    base_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    anomaly_task_dir: str = "/root/zhaozy/AnomalyEvaluator/results/qwen3_vl_expert/all",
    anomaly_epoch: int = -1,
    output_dir: str = "./output/qwen3_vl_anomaly",
    chat_template_path: str = "qwen3_vl_custom/chat_template.jinja",
    anomaly_num_tokens: int = 8,
    trainable_scope: str = "anomaly_only",
    dtype: str = "bfloat16",
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    task_dir = Path(anomaly_task_dir)
    total_state = _read_total_state(task_dir)
    task_cfg = total_state.get("config", {})
    resolved_epoch = _resolve_epoch(total_state, anomaly_epoch)

    config = Qwen3VLConfig.from_pretrained(base_model_path)
    config.use_anomaly_expert = True
    config.anomaly_num_tokens = int(task_cfg.get("num_queries", anomaly_num_tokens))
    config.anomaly_qformer_depth = int(task_cfg.get("qformer_depth", 3))
    config.anomaly_dropout = float(task_cfg.get("dropout", 0.05))
    config.anomaly_expert_task_dir = task_dir.as_posix()
    config.anomaly_expert_epoch = resolved_epoch

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[dtype]

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_path,
        config=config,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )

    anomaly_token: str = "<|anomaly_token|>"
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    processor = Qwen3VLProcessor.from_pretrained(base_model_path)
    tokenizer.add_special_tokens({"additional_special_tokens": [anomaly_token]})
    tokenizer.chat_template = Path(chat_template_path).read_text(encoding="utf-8")
    processor.tokenizer = tokenizer

    # model中的vocab size可能和tokenizer不同 (通常 model 的更大)，可能是因为 model的 embedding 矩阵预留了一些保留槽位
    model_vocab_size = config.text_config.vocab_size
    tokenizer_vocab_size = len(tokenizer)
    target_vocab_size = max(model_vocab_size, tokenizer_vocab_size)
    print(
        f"model vocab size: {model_vocab_size}, tokenizer vocab size: {tokenizer_vocab_size}, target vocab size: {target_vocab_size}"
    )
    if target_vocab_size != model_vocab_size:
        model.resize_token_embeddings(target_vocab_size)

    config.text_config.vocab_size = target_vocab_size
    config.anomaly_token_id = tokenizer.convert_tokens_to_ids(anomaly_token)

    qformer_layer_map = load_expert_layer_map(task_dir.as_posix(), epoch=resolved_epoch)
    expected_layers = list(config.vision_config.deepstack_visual_indexes)
    last_layer = config.vision_config.depth - 1
    if last_layer not in expected_layers:
        expected_layers.append(last_layer)

    if sorted(qformer_layer_map.keys()) != sorted(expected_layers):
        raise ValueError(
            "anomaly layer mismatch:"
            f" expected={sorted(expected_layers)} loaded={sorted(qformer_layer_map.keys())}"
        )

    if not hasattr(model.model, "anomaly_expert") or not hasattr(model.model, "anomaly_experts"):
        raise RuntimeError("model has no anomaly expert modules, please check anomaly model wiring")

    load_results = {}
    for layer_id, qformer in qformer_layer_map.items():
        if layer_id == last_layer:
            result = model.model.anomaly_expert.load_state_dict(qformer.state_dict(), strict=True)
        else:
            result = model.model.anomaly_experts[str(layer_id)].load_state_dict(qformer.state_dict(), strict=True)
        load_results[str(layer_id)] = {
            "missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys),
        }

    _set_trainable_scope(model, trainable_scope)
    stats = _collect_trainable_stats(model)

    model.save_pretrained(output)
    # model.save_pretrained 不会更新 config.json 中的更新值，所以显式保存 config
    config.save_pretrained(output)
    processor.save_pretrained(output)
    # procesor.save_pretrained 只会更新 tokenizer_config.json, chat_template.jinja 还是原版，所以显式保存 tokenizer
    tokenizer.save_pretrained(output)

    build_info = {
        "base_model_path": base_model_path,
        "anomaly_task_dir": task_dir.as_posix(),
        "anomaly_epoch": resolved_epoch,
        "model_vocab_size_before_resize": int(model_vocab_size),
        "tokenizer_vocab_size": int(tokenizer_vocab_size),
        "model_vocab_size_after_resize": int(config.text_config.vocab_size),
        "anomaly_token": anomaly_token,
        "anomaly_token_id": int(config.anomaly_token_id),
        "anomaly_num_tokens": int(config.anomaly_num_tokens),
        "anomaly_qformer_depth": int(config.anomaly_qformer_depth),
        "anomaly_dropout": float(config.anomaly_dropout),
        "anomaly_layers_expected": expected_layers,
        "anomaly_layers_loaded": sorted(qformer_layer_map.keys()),
        "trainable_scope": trainable_scope,
        "expert_load_results": load_results,
        **stats,
    }
    (output / "anomaly_build_info.json").write_text(
        json.dumps(build_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(build_info, ensure_ascii=False, indent=2))


def load_built_model(
    model_dir: str = "./output/qwen3_vl_anomaly",
    dtype: str = "bfloat16",
    device: str = "cuda",
    eval_mode: bool = True,
):
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[dtype]

    processor = Qwen3VLProcessor.from_pretrained(model_dir)
    # tokenizer = processor.tokenizer
    # print(tokenizer.convert_tokens_to_ids("<|anomaly_token|>"))
    # print(tokenizer.chat_template)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )

    target_device = torch.device(device)
    torch.nn.Module.to(model, device=target_device)
    if eval_mode:
        model.eval()

    build_info_path = Path(model_dir) / "anomaly_build_info.json"
    build_info = {}
    if build_info_path.exists():
        build_info = json.loads(build_info_path.read_text(encoding="utf-8"))

    return {
        "model": model,
        "processor": processor,
        "device": target_device,
        "build_info": build_info,
    }


def generate_one(
    model,
    processor,
    image_path: Path,
    user_text: str,
    max_new_tokens: int,
    device: str,
) -> str:
    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": user_text},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_anomaly_expert=True
    )
    print(text)
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        enable_anomaly_expert=True,
        num_anomaly_tokens=model.config.anomaly_num_tokens,
    )
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=False,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = out[:, input_len:]
    return processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[
        0
    ].strip()


if __name__ == "__main__":
    build_model(
        anomaly_task_dir="/root/zhaozy/AnomalyEvaluator/results/qwen3_vl_expert/realiad4",
        anomaly_epoch=1,
    )
    built = load_built_model("./output/qwen3_vl_anomaly")
    print(
        generate_one(
            built["model"],
            built["processor"],
            Path(
                "~/zhaozy/mvtec_anomaly_detection/bottle/test/good/000.png"
            ).expanduser(),
            "请判断这张图片中是否有异常，并说明理由, 同时你有没有看到若干个anomaly semantic features",
            max_new_tokens=512,
            device=built["device"],
        )
    )
