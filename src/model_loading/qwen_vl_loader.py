"""Hugging Face loader and inference wrapper for Qwen2.5-VL and Qwen3-VL models.

Supports the evaluated model variants:
- Qwen/Qwen2.5-VL-3B-Instruct
- Qwen/Qwen3-VL-2B-Instruct
- Qwen/Qwen3-VL-4B-Instruct
- Qwen/Qwen3-VL-8B-Instruct (optional 4-bit NF4 via bitsandbytes)
"""

from typing import List, Optional, Tuple
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from src.forced_choice.evaluator import build_nafc_prompt, parse_nafc_response
from src.stimulus_generation.grating_generator import Orientation, array_to_pil_rgb


DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def load_qwen_vl_model(
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    dtype: str = "float16",
    device_map: str = "auto",
    trust_remote_code: bool = False,
    load_in_4bit: bool = False,
):
    """Load processor and model from Hugging Face Hub."""
    torch_dtype = DTYPE_MAP.get(dtype, torch.float16)
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
    )

    kwargs = {
        "torch_dtype": torch_dtype,
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()
    return processor, model


def infer_nafc_choice(
    processor,
    model,
    images: List[np.ndarray],
    orientation: Orientation,
    max_new_tokens: int = 60,
    custom_prompt: Optional[str] = None,
) -> Tuple[int, str]:
    """Run one n-AFC trial through Qwen-VL and return (predicted_idx, raw_response)."""
    n_afc = len(images)
    pil_images = [array_to_pil_rgb(img) for img in images]
    prompt = custom_prompt or build_nafc_prompt(n_afc=n_afc, orientation=orientation)

    content = []
    for idx, pil_img in enumerate(pil_images):
        content.append({"type": "text", "text": f"Image {idx}:"})
        content.append({"type": "image", "image": pil_img})
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[text],
        images=pil_images,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)

    decoded = processor.batch_decode(output, skip_special_tokens=True)[0]
    return parse_nafc_response(decoded, n_afc=n_afc)
