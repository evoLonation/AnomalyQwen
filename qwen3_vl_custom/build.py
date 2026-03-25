from pathlib import Path
import json
from PIL import Image

import torch
import typer
from transformers.models.auto.tokenization_auto import AutoTokenizer

from qwen3_vl_custom.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from qwen3_vl_custom.configuration_qwen3_vl import Qwen3VLConfig
from qwen3_vl_custom.processing_qwen3_vl import Qwen3VLProcessor


def _resolve_qformer_ckpt(qformer_path: str) -> Path:
    path = Path(qformer_path)
    if path.is_file():
        return path
    if not path.exists():
        raise FileNotFoundError(f"qformer_path does not exist: {path}")

    candidates = sorted(path.glob("*.pt"))
    if not candidates:
        raise FileNotFoundError(f"no .pt checkpoints found under: {path}")
    return candidates[-1]


def _extract_qformer_state_dict(raw_ckpt: dict) -> dict:
    state_dict = raw_ckpt.get("model", raw_ckpt)

    qformer_state = {}
    for key, value in state_dict.items():
        if key.startswith("qformer."):
            qformer_state[key[len("qformer.") :]] = value
        elif key.startswith("anomaly_expert."):
            qformer_state[key[len("anomaly_expert.") :]] = value

    if not qformer_state:
        # direct QFormerEncoder state dict fallback
        qformer_state = {
            k: v
            for k, v in state_dict.items()
            if k == "query_tokens" or k.startswith("layers.")
        }

    if not qformer_state:
        raise ValueError("cannot find qformer weights in checkpoint")
    return qformer_state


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
        return

    if scope == "vision_anomaly":
        for p in model.model.visual.parameters():
            p.requires_grad = True
        if hasattr(model.model, "anomaly_expert"):
            for p in model.model.anomaly_expert.parameters():
                p.requires_grad = True
        return

    if scope == "llm_anomaly":
        for p in model.model.language_model.parameters():
            p.requires_grad = True
        if hasattr(model.model, "anomaly_expert"):
            for p in model.model.anomaly_expert.parameters():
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
    qformer_path: str = "./output/anomaly_expert",
    output_dir: str = "./output/qwen3_vl_anomaly",
    chat_template_path: str = "qwen3_vl_custom/chat_template.jinja",
    anomaly_num_tokens: int = 8,
    trainable_scope: str = "anomaly_only",
    dtype: str = "bfloat16",
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    config = Qwen3VLConfig.from_pretrained(base_model_path)
    config.use_anomaly_expert = True
    config.anomaly_num_tokens = int(anomaly_num_tokens)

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

    ckpt_file = _resolve_qformer_ckpt(qformer_path)
    raw_ckpt = torch.load(ckpt_file, map_location="cpu")
    qformer_state = _extract_qformer_state_dict(raw_ckpt)

    if not hasattr(model.model, "anomaly_expert"):
        raise RuntimeError(
            "model has no anomaly_expert, please check config.use_anomaly_expert"
        )

    load_result = model.model.anomaly_expert.load_state_dict(qformer_state)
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
        "qformer_ckpt": str(ckpt_file),
        "model_vocab_size_before_resize": int(model_vocab_size),
        "tokenizer_vocab_size": int(tokenizer_vocab_size),
        "model_vocab_size_after_resize": int(config.text_config.vocab_size),
        "anomaly_token": anomaly_token,
        "anomaly_token_id": int(config.anomaly_token_id),
        "anomaly_num_tokens": int(config.anomaly_num_tokens),
        "trainable_scope": trainable_scope,
        "qformer_missing_keys": list(load_result.missing_keys),
        "qformer_unexpected_keys": list(load_result.unexpected_keys),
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
    inputs = processor(text=[text], images=[image], return_tensors="pt")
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
