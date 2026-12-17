# Original Google Colab Notebooks

All experiments were originally executed in Google Colab (T4 GPU, FP16 precision) and are preserved here verbatim with their cell outputs for full traceability.

## Directory Guide

### `stimulus_generation/`
- [Image_generation.ipynb](stimulus_generation/Image_generation.ipynb): Initial sinusoidal grating stimulus generation across spatial frequencies and contrast levels.
- [Noisy_Images.ipynb](stimulus_generation/Noisy_Images.ipynb): FFT bandpass-filtered Gaussian noise stimulus generation (300 images).
- [image_generation_threshold_examples.ipynb](stimulus_generation/image_generation_threshold_examples.ipynb): Generates threshold-level sinusoidal grating visualizations at CPP = 0.008 and 0.016 across orientations and AFC settings.

### `qwen2_5_vl/` (`Qwen/Qwen2.5-VL-3B-Instruct`)
- [QWen_Final_prompt_checks.ipynb](qwen2_5_vl/QWen_Final_prompt_checks.ipynb): Prompt validation across single-image, YES/NO, 2-image, and 3-image tests.
- [QWen_Model_01_exploratory.ipynb](qwen2_5_vl/QWen_Model_01_exploratory.ipynb): Early multi-image n-AFC and QUEST trials.
- [QWen_model_02_positional_bias.ipynb](qwen2_5_vl/QWen_model_02_positional_bias.ipynb): Positional bias diagnostics across n-AFC target slots.
- [Model_Test_QWen_noise_distractors.ipynb](qwen2_5_vl/Model_Test_QWen_noise_distractors.ipynb): 4-AFC QUEST prototype using bandpass-filtered noise distractors.
- [2_AFC_exploratory.ipynb](qwen2_5_vl/2_AFC_exploratory.ipynb): Early 2-AFC + QUEST evaluation in CPI coordinates.
- [2_AFC_CPP.ipynb](qwen2_5_vl/2_AFC_CPP.ipynb): 5 repeated runs for 2-AFC horizontal and vertical gratings in CPP coordinates, plus median/mean CSF aggregation.
- [3_AFC_exploratory.ipynb](qwen2_5_vl/3_AFC_exploratory.ipynb): Early 3-AFC QUEST runs.
- [True_QUEST_2AFC_3AFC_tolerance.ipynb](qwen2_5_vl/True_QUEST_2AFC_3AFC_tolerance.ipynb): Full 2-AFC and 3-AFC runs plus QUEST CI stopping tolerance ablation (`0.1`, `0.2`, `0.3`).
- [4_AFC_horizontal_single_run.ipynb](qwen2_5_vl/4_AFC_horizontal_single_run.ipynb): Single-run 4-AFC horizontal check.
- [4_AFC_CPP.ipynb](qwen2_5_vl/4_AFC_CPP.ipynb): 5 repeated runs of 4-AFC horizontal gratings in CPP + median CSF aggregation.
- [5_AFC_CPP_horizontal.ipynb](qwen2_5_vl/5_AFC_CPP_horizontal.ipynb): 5 repeated runs of 5-AFC horizontal gratings in CPP + median CSF aggregation.
- [5_AFC_CPP_vertical.ipynb](qwen2_5_vl/5_AFC_CPP_vertical.ipynb): 5 repeated runs of 5-AFC vertical gratings in CPP + median CSF aggregation.
- [5_AFC_CPI.ipynb](qwen2_5_vl/5_AFC_CPI.ipynb): 5 repeated runs of 5-AFC vertical & horizontal gratings in CPI coordinates (`[1, 2, 4, 8, 16, 32, 64]`).
- [Diagonal_45_4AFC_single.ipynb](qwen2_5_vl/Diagonal_45_4AFC_single.ipynb): Single-run 4-AFC 45° diagonal check.
- [Diagonal_45_2_to_5_AFC.ipynb](qwen2_5_vl/Diagonal_45_2_to_5_AFC.ipynb): Complete 45° diagonal runs across 2-AFC, 3-AFC, 4-AFC, and 5-AFC + combined plots.
- [Diagonal_135_4_and_5_AFC.ipynb](qwen2_5_vl/Diagonal_135_4_and_5_AFC.ipynb): 5 repeated runs for 135° diagonal gratings under 4-AFC and 5-AFC.

### `qwen3_vl/` (`Qwen/Qwen3-VL-2B-Instruct`, `4B`, `8B`)
- [4_AFC_Qwen3_VL_2B_45deg.ipynb](qwen3_vl/4_AFC_Qwen3_VL_2B_45deg.ipynb): 4-AFC 45° diagonal runs on `Qwen/Qwen3-VL-2B-Instruct`.
- [4_AFC_Qwen3_VL_2B_45deg_short.ipynb](qwen3_vl/4_AFC_Qwen3_VL_2B_45deg_short.ipynb): Single-cell 4-AFC 45° diagonal setup on `Qwen/Qwen3-VL-2B-Instruct` with Colab package version output.
- [5_AFC_Qwen3_VL_2B_vertical.ipynb](qwen3_vl/5_AFC_Qwen3_VL_2B_vertical.ipynb): Repeated 5-AFC vertical runs on `Qwen/Qwen3-VL-2B-Instruct`.
- [5_AFC_Diagonal_135_Qwen3_VL_2B.ipynb](qwen3_vl/5_AFC_Diagonal_135_Qwen3_VL_2B.ipynb): 5 repeated runs for 135° diagonal 5-AFC on `Qwen/Qwen3-VL-2B-Instruct`.
- [5_AFC_Qwen3_VL_2B_all_orientations.ipynb](qwen3_vl/5_AFC_Qwen3_VL_2B_all_orientations.ipynb): Full 5-AFC evaluation across all 4 orientations (Vertical, Horizontal, 45°, 135°) and combined median CSF plotting.
- [5_AFC_Qwen3_VL_4B.ipynb](qwen3_vl/5_AFC_Qwen3_VL_4B.ipynb): Exploratory 5-AFC vertical and horizontal runs on `Qwen/Qwen3-VL-4B-Instruct`.
- [Qwen3_VL_8B_4bit_architecture.ipynb](qwen3_vl/Qwen3_VL_8B_4bit_architecture.ipynb): 4-bit NF4 `bitsandbytes` loading and module/hook inspection for `Qwen/Qwen3-VL-8B-Instruct`.

### `embedding_analysis/`
- [embedding_setup_horizontal.ipynb](embedding_analysis/embedding_setup_horizontal.ipynb): Initial horizontal threshold-conditioned embedding extraction and PCA setup.
- [internal_representation_qwen2_5_test.ipynb](embedding_analysis/internal_representation_qwen2_5_test.ipynb): Pure vision encoder forward-hook (`vision_encoder.blocks[-1]`) cosine similarity and PCA analysis on `Qwen2.5-VL-3B-Instruct`.
- [internal_representation_qwen2_5_vertical.ipynb](embedding_analysis/internal_representation_qwen2_5_vertical.ipynb): Both vision-semantic and pure-vision embeddings across 2-AFC to 5-AFC thresholds for vertical gratings (`Qwen2.5-VL-3B-Instruct`).
- [internal_representation_qwen2_5_horizontal.ipynb](embedding_analysis/internal_representation_qwen2_5_horizontal.ipynb): Both vision-semantic and pure-vision embeddings across 2-AFC to 5-AFC thresholds for horizontal gratings (`Qwen2.5-VL-3B-Instruct`).
- [internal_representation_qwen3_2b.ipynb](embedding_analysis/internal_representation_qwen3_2b.ipynb): Threshold-conditioned embedding analysis across all 4 orientations (4-AFC & 5-AFC) for `Qwen/Qwen3-VL-2B-Instruct`.
- [representation_degradation_01.ipynb](embedding_analysis/representation_degradation_01.ipynb): Threshold-centered representation degradation across `2.0T, 1.5T, 1.0T, 0.75T, 0.50T, 0.25T` for horizontal gratings (`Qwen2.5-VL-3B-Instruct`).
- [representation_degradation_exploration.ipynb](embedding_analysis/representation_degradation_exploration.ipynb): Initial validation of hidden-state embedding extraction and pairwise distance vs. contrast.
