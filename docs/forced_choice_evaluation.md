# Forced-Choice Evaluation (*n*-AFC)

Implemented in [evaluator.py](../src/forced_choice/evaluator.py).

## Why Forced-Choice Evaluation?
In psychophysics, yes/no detection tasks suffer from criterion/decision bias (an observer may say "yes" or "no" conservatively depending on phrasing). **n-Alternative Forced Choice (*n*-AFC)** removes subjective threshold criteria by presenting $n$ candidate images simultaneously—one containing the target sinusoidal grating at a uniformly randomized position `correct_idx ∈ {0, ..., n - 1}` and $n - 1$ uniform gray distractors—and requiring the model to choose which index contains the pattern.

Random-guessing chance baselines:
- **2-AFC:** $\gamma = 1/2 = 0.50$ (`50%`)
- **3-AFC:** $\gamma = 1/3 \approx 0.333$ (`33.3%`)
- **4-AFC:** $\gamma = 1/4 = 0.25$ (`25%`)
- **5-AFC:** $\gamma = 1/5 = 0.20$ (`20%`)

## Multimodal Message Construction
Instead of concatenating all $n$ tiles into one horizontal strip (which caused positional bias in early tests; see `NVIDIA_Review_[2].pptx` & `NVIDIA_Review_[3].pptx`), the evaluation pipeline passes each image individually with explicit index labels in the user turn:

```python
messages = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "Image 0:"},
        {"type": "image", "image": pil_images[0]},
        {"type": "text", "text": "Image 1:"},
        {"type": "image", "image": pil_images[1]},
        # ... up to Image n-1
        {"type": "text", "text": prompt},
    ],
}]
```

## Exact Evaluation Prompt Format (4-AFC Horizontal Example)
```text
You are given four images: Image 0, Image 1, Image 2 and Image 3.

One image contains horizontal sinusoidal stripe patterns.
The other three are uniform gray.

Compare ALL FOUR images carefully before deciding.

Identify which image has clearer repeating horizontal stripe patterns.

Give a short justification (1 line).

Strict format:
Reason: <one line>
Answer: <0, 1, 2 or 3>
```

## Response Parsing and QUEST Feedback
1. The model generates up to `max_new_tokens=60` tokens.
2. `processor.batch_decode(output, skip_special_tokens=True)[0]` is split on `"assistant"` to isolate the assistant completion.
3. Regular expression `re.search(rf"Answer:\s*([0-{n_afc - 1}])", clean)` extracts the predicted integer `pred` (or `-1` if malformed).
4. `correct = (pred == correct_idx)` is passed directly to `QuestEstimator.update(...)`.
