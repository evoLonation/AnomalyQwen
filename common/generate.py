from pathlib import Path
from typing import Any
from PIL import Image
import torch


def generate_one(
    model,
    processor,
    image_path: Path,
    user_text: str,
    max_new_tokens: int,
    device: str,
    anomaly: bool = False,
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
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        **({"enable_anomaly_expert": True} if anomaly else {}),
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


def generate_multi_turn(
    model,
    processor,
    image_path: Path,
    questions: list[str],
    max_new_tokens: int,
    device: str,
    anomaly: bool = False,
) -> list[dict[str, str]]:
    image = Image.open(image_path).convert("RGB")
    messages: list[dict[str, Any]] = []
    conversation: list[dict[str, str]] = []

    for turn_i, question in enumerate(questions):
        if turn_i == 0:
            user_content: list[dict[str, Any]] = [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": question},
            ]
        else:
            user_content = [{"type": "text", "text": question}]

        user_msg = {"role": "user", "content": user_content}
        messages.append(user_msg)

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            **({"enable_anomaly_expert": True} if anomaly else {}),
        )
        inputs = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()
        }

        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
            )

        input_len = inputs["input_ids"].shape[1]
        new_tokens = out[:, input_len:]
        answer = processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[
            0
        ].strip()

        assistant_msg = {
            "role": "assistant",
            "content": [{"type": "text", "text": answer}],
        }
        messages.append(assistant_msg)
        conversation.append({"input": question, "output": answer})

    return conversation
