# Research Overview

## Project Title
**Contrast Sensitivity Function (CSF) Evaluation of Vision-Language Models**

This project is an NVIDIA–KLE Tech Centre for Intelligent Mobility (CIM) Minor Research Project (BE VI Semester, 2025–2026) conducted in the Department of Electronics and Communication Engineering, KLE Technological University, Hubballi, under the guidance of **Dr. Ujwala Patil** (KLE Tech Mentor) and **Robin Jenkin** (NVIDIA Mentor).

## Problem Statement
Evaluate and compare the contrast sensitivity characteristics of Vision-Language Models (VLMs) using psychophysical *n*-Alternative Forced Choice (*n*-AFC) experiments, QUEST-based Bayesian adaptive threshold estimation, and controlled sinusoidal grating stimuli across multiple orientations, complemented by threshold-conditioned internal embedding analysis.

## Research Motivation
While modern Vision-Language Models achieve strong performance on high-level semantic benchmarks (image captioning, visual question answering, multimodal reasoning), task accuracy alone does not reveal how these models perceive low-level visual attributes such as contrast, spatial frequency, and orientation.

In biological vision science, the Contrast Sensitivity Function (CSF) characterizes perceptual limits across spatial frequencies and contrast levels far more completely than high-contrast visual acuity tests. Applying psychophysics-inspired CSF evaluation to VLMs reveals:
- Frequency-dependent sensitivity profiles (low-pass, high-pass, or band-pass behavior).
- Orientation anisotropies (e.g., cardinal vs. oblique grating sensitivity).
- Multi-image comparison biases (such as positional bias observed in early experiments).
- Internal representation stability near behavioral detection thresholds.

## Research Objectives
1. To generate controlled sinusoidal grating stimuli across spatial frequencies, contrast levels, and orientations for evaluating Vision-Language Models.
2. To estimate contrast detection thresholds using *n*-AFC experiments (2-AFC, 3-AFC, 4-AFC, 5-AFC) and QUEST-based Bayesian adaptive methods.
3. To analyze contrast sensitivity across four stimulus orientations (vertical 0°, horizontal 90°, 45° diagonal, and 135° diagonal).
4. To compare the visual perception performance and threshold-conditioned internal representations across evaluated Vision-Language Models (`Qwen2.5-VL` and `Qwen3-VL`).

## Scope and Evaluated Models
- **Primary Complete Behavioral Benchmark (2-AFC to 5-AFC × 4 Orientations × 7 Spatial Frequencies):**
  - `Qwen/Qwen2.5-VL-3B-Instruct`
  - `Qwen/Qwen3-VL-2B-Instruct`
- **Exploratory / Partial Model Evaluations (documented as partial/uncompleted full sweeps):**
  - `Qwen/Qwen3-VL-4B-Instruct` (5-AFC vertical and horizontal exploratory runs)
  - `Qwen/Qwen3-VL-8B-Instruct` (4-bit NF4 quantized loading and vision hook inspection)
  - Earlier LLaVA multi-image positional bias check noted in project reviews (`NVIDIA_Review_[2].pptx`).
