"""n-AFC prompt builder, trial assembly, and strict response parser."""

import re
from typing import List, Tuple
import numpy as np

from src.stimulus_generation.grating_generator import (
    Orientation,
    generate_grating,
    generate_plain,
)


ORIENTATION_DESCRIPTIONS = {
    "vertical": "vertical sinusoidal stripe patterns",
    "horizontal": "horizontal sinusoidal stripe patterns",
    "diagonal_45": "diagonal sinusoidal stripe patterns",
    "diagonal_135": "diagonal sinusoidal stripe patterns",
}

NUMBER_WORDS = {
    2: "two",
    3: "three",
    4: "four",
    5: "five",
}

DISTRACTOR_WORDS = {
    2: "The other is uniform gray.",
    3: "The other two are uniform gray.",
    4: "The other three are uniform gray.",
    5: "The other four are uniform gray.",
}


def build_nafc_prompt(n_afc: int, orientation: Orientation) -> str:
    """Construct the exact structured n-AFC prompt used in the evaluation notebooks."""
    if n_afc not in NUMBER_WORDS:
        raise ValueError(f"n_afc must be 2, 3, 4, or 5; got {n_afc}.")
    pattern_desc = ORIENTATION_DESCRIPTIONS[orientation]
    labels = [f"Image {i}" for i in range(n_afc)]
    label_list = ", ".join(labels[:-1]) + f" and {labels[-1]}"
    choices = ", ".join(str(i) for i in range(n_afc - 1)) + f" or {n_afc - 1}"
    all_word = NUMBER_WORDS[n_afc].upper()
    if n_afc == 2:
        compare_line = "Compare BOTH images carefully before deciding."
    else:
        compare_line = f"Compare ALL {all_word} images carefully before deciding."

    return (
        f"You are given {NUMBER_WORDS[n_afc]} images: {label_list}.\n\n"
        f"One image contains {pattern_desc}.\n"
        f"{DISTRACTOR_WORDS[n_afc]}\n\n"
        f"{compare_line}\n\n"
        f"Identify which image has clearer repeating {pattern_desc}.\n\n"
        "Give a short justification (1 line).\n\n"
        "Strict format:\n"
        "Reason: <one line>\n"
        f"Answer: <{choices}>"
    )


def build_nafc_trial(
    n_afc: int,
    cpp: float,
    contrast: float,
    orientation: Orientation,
    size: int = 256,
    rng: np.random.Generator = None,
) -> Tuple[List[np.ndarray], int]:
    """Build n-AFC candidate images (1 target grating + n-1 plain distractors)."""
    generator = rng if rng is not None else np.random.default_rng()
    correct_idx = int(generator.integers(0, n_afc))
    plain = generate_plain(size=size)
    grating = generate_grating(
        size=size,
        cpp=cpp,
        contrast=contrast,
        orientation=orientation,
    )
    images = [plain.copy() for _ in range(n_afc)]
    images[correct_idx] = grating
    return images, correct_idx


def parse_nafc_response(decoded_text: str, n_afc: int) -> Tuple[int, str]:
    """Extract predicted index from VLM response matching `Answer: <idx>`."""
    clean = (
        decoded_text.split("assistant")[-1].strip()
        if "assistant" in decoded_text
        else decoded_text.strip()
    )
    max_digit = n_afc - 1
    match = re.search(rf"Answer:\s*([0-{max_digit}])", clean)
    pred = int(match.group(1)) if match else -1
    return pred, clean
