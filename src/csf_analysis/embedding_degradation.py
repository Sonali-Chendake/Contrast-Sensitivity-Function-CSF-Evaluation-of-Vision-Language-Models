"""Threshold-conditioned internal representation and embedding degradation analysis.

Implements both extraction methods verified in the notebooks:
1. Pure vision encoder hook on `model.model.visual.blocks[-1]` (mean-pooled visual tokens).
2. Joint vision-semantic hidden state extraction from `outputs.hidden_states[-1]`
   mean-pooled across sequence tokens with prompt `"Describe the image."`.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
import torch
import torch.nn.functional as F

from src.stimulus_generation.grating_generator import (
    Orientation,
    array_to_pil_rgb,
    generate_grating,
)


def extract_vision_semantic_embedding(
    processor,
    model,
    image_array: np.ndarray,
    prompt: str = "Describe the image.",
) -> np.ndarray:
    """Extract L2-normalized last-layer hidden state mean embedding."""
    pil_image = array_to_pil_rgb(image_array)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[text],
        images=[pil_image],
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

    hidden = outputs.hidden_states[-1]
    emb = hidden.mean(dim=1)
    emb = F.normalize(emb, p=2, dim=-1)
    return emb.squeeze().float().cpu().numpy()


def extract_pure_vision_embedding(
    processor,
    model,
    image_array: np.ndarray,
) -> np.ndarray:
    """Extract L2-normalized embedding directly from the last vision transformer block."""
    captured = {}
    vision_encoder = model.model.visual

    def _hook(module, inp, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.dim() == 3:
            h = h.squeeze(0)
        captured["emb"] = h.float().mean(dim=0).detach().cpu()

    try:
        handle = vision_encoder.blocks[-1].register_forward_hook(_hook)
    except AttributeError:
        handle = vision_encoder.encoder.layers[-1].register_forward_hook(_hook)

    try:
        pil_image = array_to_pil_rgb(image_array)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": "x"},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(
            text=[text],
            images=[pil_image],
            padding=True,
            return_tensors="pt",
        )
        vis_device = next(vision_encoder.parameters()).device
        inputs = {
            k: v.to(vis_device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }
        with torch.no_grad():
            pv = inputs["pixel_values"]
            thw = inputs.get("image_grid_thw", None)
            if thw is not None:
                vision_encoder(pv, grid_thw=thw)
            else:
                vision_encoder(pv)
        if "emb" not in captured:
            raise RuntimeError("Vision encoder hook did not capture embeddings.")
        emb = F.normalize(captured["emb"], dim=-1)
        return emb.numpy()
    finally:
        handle.remove()


def analyze_threshold_conditioned_degradation(
    processor,
    model,
    thresholds: Dict[float, float],
    orientation: Orientation = "vertical",
    mode: str = "vision_semantic",
    multipliers: Optional[List[float]] = None,
    size: int = 256,
) -> pd.DataFrame:
    """Compute cosine similarity relative to contrast=1.0 across threshold-scaled contrasts."""
    mults = multipliers or [2.0, 1.5, 1.0, 0.75, 0.50, 0.25]
    extractor = (
        extract_pure_vision_embedding
        if mode == "pure_vision"
        else extract_vision_semantic_embedding
    )

    rows = []
    for cpp, threshold in sorted(thresholds.items()):
        ref_img = generate_grating(size=size, cpp=cpp, contrast=1.0, orientation=orientation)
        e_ref = extractor(processor, model, ref_img)

        contrasts = np.clip([m * threshold for m in mults], 0.001, 1.0)
        for mult, contrast in zip(mults, contrasts):
            stim = generate_grating(
                size=size,
                cpp=cpp,
                contrast=float(contrast),
                orientation=orientation,
            )
            emb = extractor(processor, model, stim)
            sim = float(1.0 - cosine(emb, e_ref))
            rows.append(
                {
                    "cpp": float(cpp),
                    "threshold": float(threshold),
                    "multiplier": float(mult),
                    "contrast": float(contrast),
                    "normalized_contrast": float(contrast / threshold) if threshold > 0 else np.nan,
                    "cosine_similarity": sim,
                    "mode": mode,
                }
            )
    return pd.DataFrame(rows)
