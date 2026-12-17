# Vision-Language Model Information

Implemented in [qwen_vl_loader.py](../src/model_loading/qwen_vl_loader.py).

## Evaluated Models

### 1. `Qwen/Qwen2.5-VL-3B-Instruct` (Primary Complete Benchmark)
- **Hugging Face ID:** `Qwen/Qwen2.5-VL-3B-Instruct`
- **Loader:** `AutoProcessor` + `AutoModelForImageTextToText` (`transformers`)
- **Precision & Device:** `torch.float16`, `device_map="auto"`
- **Hardware Used:** Google Colab Tesla T4 GPU (16 GB VRAM)
- **Evaluation Coverage:** Complete 2-AFC, 3-AFC, 4-AFC, and 5-AFC across all 4 orientations (Vertical, Horizontal, 45°, 135°) and 7 spatial frequencies (`0.004–0.256` CPP), plus threshold-conditioned pure visual (`vision_encoder.blocks[-1]`) and vision-semantic (`outputs.hidden_states[-1]`) embedding analysis.

### 2. `Qwen/Qwen3-VL-2B-Instruct` (Cross-Generation Complete Benchmark)
- **Hugging Face ID:** `Qwen/Qwen3-VL-2B-Instruct`
- **Loader:** `AutoProcessor` + `AutoModelForImageTextToText`
- **Precision & Device:** `torch.float16`, `device_map="auto"`
- **Evaluation Coverage:** Complete 2-AFC, 3-AFC, 4-AFC, and 5-AFC across all 4 orientations (Vertical, Horizontal, 45°, 135°) and 7 spatial frequencies (`0.004–0.256` CPP; 5-run 5-AFC matrices recorded in `results.xlsx` and `5_AFC_Qwen3_VL_2B_all_orientations.ipynb`), plus threshold-conditioned embedding analysis (`Internal_Qwen3.ipynb`).

### 3. `Qwen/Qwen3-VL-4B-Instruct` (Partial / Exploratory)
- **Hugging Face ID:** `Qwen/Qwen3-VL-4B-Instruct`
- **Loader:** `AutoProcessor` + `AutoModelForImageTextToText` with `trust_remote_code=True`, `torch.float16`, `device_map="auto"`
- **Evaluation Coverage:** Exploratory 5-AFC vertical and horizontal runs in [5_AFC_Qwen3_VL_4B.ipynb](../notebooks/qwen3_vl/5_AFC_Qwen3_VL_4B.ipynb) (partial; full 4-orientation × 4-AFC comparison matrix not completed).

### 4. `Qwen/Qwen3-VL-8B-Instruct` (Architecture & 4-bit Quantization Check)
- **Hugging Face ID:** `Qwen/Qwen3-VL-8B-Instruct`
- **Loader:** `Qwen3VLForConditionalGeneration` with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")`
- **Evaluation Coverage:** Architecture and module naming inspection (`Qwen3VLVisionModel` with 27 `Qwen3VLVisionBlock` layers and 36 language model layers) in [Qwen3_VL_8B_4bit_architecture.ipynb](../notebooks/qwen3_vl/Qwen3_VL_8B_4bit_architecture.ipynb); no full CSF sweep executed.

## Observed Behavioral Differences (From Verified Results)
- **Both `Qwen2.5-VL-3B` and `Qwen3-VL-2B` exhibit band-pass-like CSF curves** across spatial frequencies, with peak sensitivity in intermediate-to-high frequencies (`0.032–0.128` CPP).
- **Orientation Sensitivity:**
  - `Qwen2.5-VL-3B` achieved its strongest peak sensitivity on **vertical** gratings (`0.128` CPP) and remained frequency-selective across all orientations.
  - `Qwen3-VL-2B` achieved notably lower thresholds (higher sensitivity) on **oblique orientations (`45°` and `135°`)** under higher *n*-AFC settings (`4-AFC` and `5-AFC`), including flat threshold floors (`0.003–0.004`) at low-to-mid frequencies in `5-AFC`.
- **Comparative Caution:** Because `Qwen2.5-VL-3B` (3B) and `Qwen3-VL-2B` (2B) differ in parameter count, architecture, and training recipes, these observations describe their measured behavior under this specific *n*-AFC sinusoidal grating protocol rather than universal superiority of one model family over another.
