# EcoSmart: Bilingual Municipal Waste Segregation System (TAR-Net v3)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2BCUDA-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![SWM Rules 2026](https://img.shields.io/badge/Compliance-SWM%20Rules%202026-green.svg)]()

**EcoSmart** is an end-to-end computer vision and web deployment framework for source-level municipal solid waste segregation in India, aligned with **India's Solid Waste Management (SWM) Rules, 2026**. Powered by **TAR-Net v3 (Texture-Aware Residual Attention Network)**, the system combines semantic RGB representation learning with explicit high-frequency Sobel edge extraction and CBAM spatial-channel attention to accurately classify reflective, transparent, and crinkled waste items—achieving **95.85% test accuracy** and a **0.9475 Macro F1-score**.

---

## Key Features

- **Dual-Stream Hybrid Architecture (`TAR-Net v3`):** Fuses an **EfficientNet-B0** semantic RGB stream with a custom 4-layer scratch-trained **Sobel gradient-magnitude CNN** via dilated depthwise separable convolutions ($\text{dilation}=2$) and **Convolutional Block Attention Module (CBAM)** refinement.
- **Leakage-Free Dataset Curation:** MD5 cryptographic deduplication across 2,548 raw samples (eliminating cross-split data leakage to yield 2,545 unique images), supplemented with localized real-world Indian `trash` samples and **HSV-thresholded background neutralization** ($S < 30, V > 215$).
- **4-View Test-Time Augmentation (TTA):** Deterministic logit averaging across original, horizontal flip, vertical flip, and $90^\circ$ rotation views for calibrated confidence estimates.
- **SWM Rules, 2026 Bilingual Guidance:** Automatically maps predictions into statutory disposal streams (*Dry Recyclable Blue Bin* vs. *Residual / Special Care Stream*) with actionable instructions in **English** and **Hindi**, confidence-gated fallback prompts ($<75\%$ threshold), and **Eco-Points** gamification.

---

## Model Architecture & Benchmark Results

All experiments were evaluated on a strictly held-out 15% stratified test split (**386 images**) trained on an NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM).

| Model / Architectural Variant | Parameters | Std. Test Acc. (%) | 4-View TTA Acc. (%) | TTA Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| MobileNetV2 Baseline (RGB Only) | 2,231,558 | 90.93% | — | 0.9023 |
| Ablation 1: Semantic Backbone Only (No Edge, No CBAM) | 1,145,382 | 93.52% | 93.01% | 0.9186 |
| Ablation 2: Semantic Backbone + CBAM (No Sobel Stream) | 1,161,864 | 92.75% | 91.97% | 0.9085 |
| TAR-Net v2 (MobileNetV3-Small + Sobel + CBAM) | 1,224,792 | 93.01% | 94.04% | 0.9319 |
| **TAR-Net v3 (EfficientNet-B0 + Sobel + CBAM) [Proposed]** | **4,485,556** | **94.56%** | **95.85%** | **0.9475** |

---

## Dataset Distribution

| Waste Category | Unique Total | Train (70%) | Validation (15%) | Test (15%) | SWM Rules, 2026 Disposal Stream |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cardboard** | 403 | 282 | 60 | 61 | Dry Recyclable Waste (Blue Bin) |
| **Glass** | 501 | 350 | 75 | 76 | Dry Recyclable Waste (Blue Bin) |
| **Metal** | 409 | 286 | 61 | 62 | Dry Recyclable Waste (Blue Bin) |
| **Paper** | 594 | 415 | 89 | 90 | Dry Recyclable Waste (Blue Bin) |
| **Plastic** | 480 | 336 | 72 | 72 | Dry Recyclable Waste (Blue Bin) |
| **Trash** | 158 | 110 | 23 | 25 | Residual / Special Care Stream |
| **Total** | **2,545** | **1,779** | **380** | **386** | — |

---

## Repository Structure

```text
├── app.py                              # Self-contained FastAPI web server & UI
├── research.ipynb                      # End-to-end training, ablation, TTA & IEEE figure generation
├── ecosmart_results_v3/
│   ├── best_tarnet_v3.pth              # Trained TAR-Net v3 model weights (not tracked if >100MB)
│   ├── Fig1_Ablation_Comparison.png    # 300 DPI ablation benchmark chart
│   ├── Fig2_Classwise_Metrics.png      # 300 DPI per-class precision/recall/F1 chart
│   ├── Fig3_ROC_Curves.png             # 300 DPI multi-class ROC-AUC curves
│   ├── Fig4_DualStream_Attention.png   # Sobel edge & CBAM spatial attention visualization
│   └── IEEE_TARNetV3_ConfusionMatrix.png
├── .gitignore
└── README.md
