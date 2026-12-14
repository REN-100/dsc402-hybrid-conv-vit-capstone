# Hybrid ConvStem-ViT for Automated E-Commerce Apparel Cataloguing

Course: DSC 402: Deep Learning and Computer Vision (Module 8 Capstone Mini-Project)  
Author: Rewel Mumbo (Registration Number: ST01/0033/2023)  
Institution: School of Science and Technology, The Open University of Kenya

## Overview and Problem Statement

Online fashion marketplaces process tens of thousands of seller-uploaded garment images daily, yet manual category tagging produces costly routing errors across visually overlapping apparel classes such as shirts, pullovers, coats, and T-shirts. Pure Convolutional Neural Networks (CNNs) extract strong local seam and collar edges through translation-equivariant kernels, whereas pure patch-based Vision Transformers (ViTs) capture global garment silhouette proportions via self-attention but suffer high sample complexity on raw pixel patches. This repository implements and benchmarks a Hybrid Convolutional-Stem Vision Transformer (`Hybrid_ConvStem_ViT`) on the 70,000-image Fashion-MNIST benchmark, combining overlapping strided `3 x 3` convolutional tokenisation with a multi-head self-attention Transformer encoder.

## Key Experimental Results (10,000 Unseen Official Test Images)

| Model Architecture | Parameters | Top-1 Accuracy (%) | Top-3 Accuracy (%) | Macro F1 | Macro ROC-AUC | Upper-Body Tops Slice (%) |
|---|---:|---:|---:|---:|---:|---:|
| Uniform Prior Heuristic | 10 | 10.00 | 30.00 | 0.0182 | 0.5000 | 10.00 |
| Ridge Linear Pixels | 7,850 | 81.19 | 95.40 | 0.8076 | 0.9704 | 67.60 |
| Vanilla Patch ViT (`4x4` patches) | 51,562 | 83.14 | 98.32 | 0.8297 | 0.9833 | 70.57 |
| Baseline Pure CNN | 47,586 | 85.88 | 98.43 | 0.8596 | 0.9880 | 76.55 |
| Hybrid ConvStem-ViT (Proposed) | 74,722 | 88.22 | 98.91 | 0.8833 | 0.9908 | 78.35 |

## Repository Structure

```text
dsc402-hybrid-conv-vit-capstone/
|-- README.md
|-- requirements.txt
|-- src/
|   |-- train_and_evaluate.py      # Reproducible training, baseline evaluation, and plotting script
|   |-- capstone_results.json      # Verified out-of-sample test metrics and 95% bootstrap CIs
|-- notebooks/
|   |-- DSC402_Module8_Capstone_Hybrid_ConvViT.ipynb
|-- figures/
|   |-- capstone_fig1_eda.png
|   |-- capstone_fig2_learning_curves.png
|   |-- capstone_fig3_cm_and_f1.png
|   |-- capstone_fig4_attention_cases.png
|-- docs/
|   |-- Presentation_8_10_Minutes.md
```

## How to Reproduce

```bash
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/train_and_evaluate.py
```
