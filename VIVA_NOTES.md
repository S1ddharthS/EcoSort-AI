# EcoSort AI — Viva Voce & Oral Defense Preparation Guide

> **Course Context**: Emerging Technologies: A Primer (22ETP58)  
> **Project Title**: EcoSort AI – An Intelligent Waste Classification and Recycling Recommendation System  
> **Target Audience**: Examiners, Evaluators, Technical Panels, and Students defending this project.

---

## 1. Executive Summary & Problem Pitch (30-Second Elevator Pitch)

"EcoSort AI is an intelligent, privacy-first waste sorting assistant designed to solve municipal recycling contamination. Improper waste sorting costs billions globally in rejected recyclable batches and landfill methane emissions. EcoSort AI allows a user to photograph an item or use their device camera to instantly identify which of six common waste streams it belongs to—**plastic, paper, cardboard, glass, metal, or organic**. 

Unlike black-box classifiers that make wild guesses on unclear images, EcoSort AI features a **temperature-calibrated confidence-thresholding system** (refusing to guess below 60% confidence) and provides **Grad-CAM visual explainability**, showing users exactly which visual features guided the decision. Backed by a fine-tuned **EfficientNetV2B0** architecture with 4-view Test-Time Augmentation (TTA), it achieves a real measured **96.97% test accuracy** (`95% CI: 95.85%–97.98%`) across 989 held-out multi-source images and **96.83% accuracy** (`581/600`) on unseen external real-world waste photos, while exporting to a compact `25.96 MB` CPU-friendly model."

---

## 2. Core Technical Architecture

### 2.1 The Machine Learning Pipeline
- **Base Architecture**: **EfficientNetV2B0** (pre-trained on ImageNet-1k), upgraded from our earlier MobileNetV2 baseline (`93.52%` TrashNet / `85.0%` real-world) to dramatically boost real-world generalization across cardboard, glass variants, and plastic.
- **Why EfficientNetV2B0 over ResNet50 or ViT?**:
  - *Fused-MBConv + MBConv Blocks & Compound Scaling*: Richer multi-scale texture representation (critical for telling crumpled paper vs cardboard or amber/green/clear glass apart) at just **6,251,350 parameters** (`25.96 MB` saved `.keras` without optimizer state) compared to ~25M–86M for ResNet50/ViT-B.
  - *Multi-Source Leak-Free Dataset*: Curated **6,577** images from **TrashNet** and **Garbage12**, removing `2,381` exact MD5 duplicates and `8` perceptual near-duplicates/cross-class collisions (`dHash64` + `32×32 RGB MAD <= 2.5`) before stratified 70/15/15 splitting (`4,599 / 989 / 989`).
- **Input Dimension**: `224 × 224 × 3` RGB normalized to `[0, 1]` externally, scaled via in-graph `Rescaling(255.0)` for EfficientNetV2's built-in preprocessing layers.
- **Training & Serving Strategy**:
  1. *Stage 1 (Head Feature Extraction)*: Frozen `EfficientNetV2B0` base; trained `GlobalAveragePooling2D -> LayerNormalization -> Dropout(0.30) -> Dense(256, swish, L2) -> Dropout(0.20) -> Dense(6, softmax)` for 6 epochs with `AdamW` (`lr=1e-3`, MixUp `alpha=0.12`, label smoothing `0.05`, and geometric/photometric augmentations), reaching `94.64%` validation accuracy.
  2. *Stage 2 (Deep Fine-Tuning)*: Unfroze the top 75% of backbone layers (keeping `BatchNormalization` layers frozen for stability), trained with `AdamW` (`weight_decay=1e-4`) + `CosineDecay` (`initial_lr=2e-4`), peaking at **`97.57%` validation accuracy** (Epoch 15).
  3. *Test-Time Augmentation (TTA) & Calibration*: Averages predictions across 4 deterministic views (`original`, horizontal flip, 88% center crop, flipped crop) compiled with `@tf.function`, then applies validation-fitted Temperature Scaling (`T = 0.5920`), reducing test ECE from `0.0744` to `0.0102`.

### 2.2 Explainable AI: Grad-CAM (Gradient-Weighted Class Activation Mapping)
- **Concept**: Neural networks often suffer from the "black box" criticism. Grad-CAM visualizes what the model "looked at" when predicting a class.
- **How it works mathematically**:
  1. Take the feature activation map $A^k$ of the last spatial layer (`top_activation`, exposed via `feature_extractor`).
  2. Compute the gradient of the class score $y^c$ with respect to feature map activations:
     $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$
  3. Weight each activation map by its gradient importance $\alpha_k^c$ and apply a ReLU to retain only features that positively correlate with the predicted class:
     $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
  4. Resize the resulting 2D heatmap to the original image dimensions using bilinear interpolation, colorize using OpenCV's `COLORMAP_JET`, and alpha-blend ($40\%$ heatmap, $60\%$ original image).

### 2.3 Software & Web Architecture
- **Flask Application Factory**: Uses modular blueprints, custom error handlers, and strict HTTP status codes.
- **Database (SQLite)**: Configured in `WAL` (Write-Ahead Logging) mode with foreign keys enabled.
- **Security & Reliability**:
  - Image validation pipeline checking magic bytes, MIME types, image dimensions (capped at 25 megapixels to stop decompression bombs), and file size (capped at 5 MB).
  - Sliding-window in-memory rate limiter per IP address to prevent denial-of-service abuse.
  - Zero third-party CDN runtime dependencies; all web fonts (Inter, Sora) and SVGs are self-hosted for local reliability.

---

## 3. Real Experimental Results & Comparison

| Metric | EfficientNetV2B0 (4-View TTA, Current) | Prior MobileNetV2 Baseline | Historical Custom CNN | Impact / Significance |
| :--- | :---: | :---: | :---: | :--- |
| **Held-Out Test Accuracy** | **96.97%** (`95% CI: 95.85%–97.98%`) | 93.52% (TrashNet-led) | 46.56% | **+3.45%** on harder multi-source test set (`n=989`) |
| **Macro F1-Score** | **96.78%** (`95% CI: 95.59%–97.81%`) | 92.48% | 42.59% | Balanced high F1 across all six waste classes |
| **Unseen Real-World Acc (`Garbage12`)** | **96.83%** (581/600) | 85.00% (255/300) | — | **+11.83%** lift on wild non-studio photos |
| **Test ECE (Calibration)** | **0.0102** (`T=0.592`, fit on `val`) | Uncalibrated | — | Reliable confidence (`97.6%` acc @ `0.60` gate) |
| **Model Footprint** | **6,251,350 params (`25.96 MB`)** | 2,265,670 params | ~1.8–2.5M | Slim optimizer-stripped CPU-ready export |

### Per-Class Held-Out Test Breakdown (`989` images, 4-View TTA):
- **Organic**: 98.7% precision, 98.7% recall (**F1: 98.7%**, `n=148`) — food & biological textures.
- **Glass**: 98.3% precision, 96.7% recall (**F1: 97.5%**, `n=303`) — brown, green, and clear bottles/jars (`78% -> 96%` externally).
- **Cardboard**: 97.0% precision, 97.8% recall (**F1: 97.4%**, `n=134`) — lifted real-world external accuracy from 68% to 98%.
- **Paper**: 96.8% precision, 96.8% recall (**F1: 96.8%**, `n=158`) — crisp separation from cardboard.
- **Plastic**: 97.6% precision, 93.9% recall (**F1: 95.7%**, `n=130`) — `80% -> 94%` on unseen real-world bottles/containers.
- **Metal**: 91.2% precision, 98.3% recall (**F1: 94.6%**, `n=116`) — metallic cans & containers (`88% -> 98%` externally).

---

## 4. Frequent Examiner Questions & Model Answers

### Q1: Why didn't you train a Vision Transformer (ViT) or ResNet152?
**Answer**: "Vision Transformers require huge pre-training or massive datasets to overcome weaker spatial inductive biases, and ResNet152 has ~60M parameters (`>230 MB`), which slows down CPU serving and bloats deployment. By combining **EfficientNetV2B0** (6.25M parameters, `25.96 MB` optimizer-stripped `.keras`), multi-source deduplicated training (`6,577` images), MixUp + label smoothing, and `@tf.function`-compiled 4-view TTA, we achieve **96.97% held-out accuracy** and **96.83% unseen real-world accuracy** smoothly on CPU."

### Q2: What happens if someone uploads a picture of a dog or a shoe?
**Answer**: "This is where our safety thresholding is critical. In a traditional softmax network with $K=6$, the network is forced to distribute probabilities across the 6 waste classes. However, out-of-domain images typically yield diffuse probabilities where no single class reaches a confident score. When the top class probability is below our calibrated threshold of `0.60`, EcoSort AI triggers the **'Not Sure' fallback state**. It transparently informs the user that the item cannot be confidently identified and suggests manual guide lookup rather than misclassifying it."

### Q3: How do you prevent image decompression bomb attacks?
**Answer**: "In `ml/preprocess.py`, we implement strict defensive checks before feeding images to Pillow or TensorFlow. First, we inspect the file length to reject payloads larger than 5 MB. Second, we verify header magic numbers (`\xFF\xD8\xFF` for JPEG, `\x89PNG` for PNG, `RIFF...WEBP` for WEBP). Third, we inspect dimensions to reject images larger than 25,000,000 pixels (`Pillow.Image.DecompressionBombError` mitigation) and smaller than 32x32 pixels."

### Q4: How is Grad-CAM useful for the end user?
**Answer**: "Grad-CAM serves two purposes:
1. *Trust & Transparency*: It shows the user which part of the photo the model evaluated (for instance, the neck of a bottle or the corrugated edge of cardboard).
2. *Debugging & Bias Detection*: If an image is classified as paper because of text in the background rather than the object itself, Grad-CAM reveals this immediately, allowing us to spot spurious correlations."

### Q5: What are the current limitations of the system?
**Answer**: 
1. *Multi-material composite objects*: Items like coffee cups (paper exterior with plastic polyethylene lining) contain mixed materials requiring specialized separation.
2. *Lighting and Occlusion*: Severe shadows or heavy occlusion can degrade confidence.
3. *Local Municipal Divergence*: What is recyclable in one city (e.g., certain plastics like #5 PP) may not be collected curbside in another. We address this in the UX by explicitly tagging variable rules with 'Depends on your area' and linking to guidance."

---

## 5. Summary of College Requirements Met
- **Real working code**: Tested end-to-end with 86 automated unit, API, dataset-integrity, ML-service, and Playwright browser tests.
- **Zero fake data or mock metrics**: All evaluation statistics derived from the held-out test split.
- **Responsive & Accessible**: Works across smartphone, tablet, and desktop viewports.
- **Course Integration**: Fully aligned with syllabus guidelines for *Emerging Technologies: A Primer (22ETP58)*.
