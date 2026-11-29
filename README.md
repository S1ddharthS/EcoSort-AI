# EcoSort AI – Intelligent Waste Classification & Recycling Recommendation System

> **College Project — Emerging Technologies: A Primer (22ETP58)**  
> An end-to-end computer-vision web application that identifies six common waste categories from photographs or live webcam captures, provides transparent Grad-CAM visual explanations, and offers actionable, localized recycling and disposal instructions.

---

## 🌟 Key Features

1. **Six-Class Waste Classification**:
   - Accurately classifies items into: **Plastic**, **Paper**, **Cardboard**, **Glass**, **Metal**, and **Organic waste**.
2. **Transfer Learning with EfficientNetV2B0 + 4-View TTA**:
   - Real measured **96.66% test accuracy** (`95% CI: 95.55%–97.67%`) and **96.52% macro F1-score** across **989** held-out multi-source test images, plus **96.00% accuracy** (576/600) on unseen external real-world `Garbage12` images (up from 85.0% with the prior MobileNetV2 model).
3. **Temperature Calibration & Honest "Not Sure" Fallback (Safe AI)**:
   - Validation-fitted temperature scaling (`T = 0.592`) cuts test Expected Calibration Error (ECE) from `0.0711` to `0.0114`, pairing a calibrated `0.60` confidence gate (`98.2%` coverage, `97.4%` selective accuracy) with "Not Sure" uncertainty handling so low-confidence guesses never contaminate recycling bins.
4. **Transparent AI & Grad-CAM Explainability**:
   - Generates Gradient-weighted Class Activation Mapping (Grad-CAM) heatmaps from the `feature_extractor` activation tensor overlaid on the uploaded photo to highlight decisive regions.
5. **Live Camera & Drag-and-Drop Upload**:
   - Supports live capture directly in browser with mobile-friendly camera framing and graceful permission fallback, as well as file upload (JPEG, PNG, WEBP).
6. **Local SQLite History & Filtering**:
   - All classifications are stored locally in SQLite with thumbnail previews. Supports category filtering, individual item deletion, and full history clearing.
7. **Educational Recycling Guides & Search**:
   - Comprehensive guides for all six categories detailing typical bin colors, accepted items ("What belongs"), excluded items ("Keep it out"), prep steps, and environmental impact facts.
8. **Clean, Accessible UI with Dark Mode**:
   - Mobile-first responsive layout (tested at 375px, 768px, and 1440px), WCAG-friendly contrast, skip links, keyboard navigation, and theme persistence.

---

## 📊 Measured Model Performance

Evaluated on **989** unseen held-out test images (from a curated, deduplicated **6,577-image** multi-source dataset combining TrashNet and Garbage12 with 70/15/15 stratified splits) using 4-view Test-Time Augmentation (TTA) and validation-calibrated temperature scaling (`T = 0.592`):

| Waste Category | Test Images | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Plastic** | 130 | 97.5% | 90.0% | **93.6%** |
| **Paper** | 158 | 96.9% | 98.1% | **97.5%** |
| **Cardboard** | 134 | 97.8% | 98.5% | **98.1%** |
| **Glass** | 303 | 96.7% | 97.0% | **96.9%** |
| **Metal** | 116 | 93.4% | 97.4% | **95.4%** |
| **Organic** | 148 | 97.3% | 98.0% | **97.6%** |
| **Overall (Macro Avg)** | **989** | **96.6%** | **96.5%** | **96.52%** |
| **Overall Accuracy (4-View TTA)** | **989** | — | — | **96.66%** (`95% CI: 95.55%–97.67%`) |

- **Ablation & Calibration**: Single-view `EfficientNetV2B0` scored **96.46%** (`96.32%` macro F1); adding 4-view TTA reached **96.66%**. Per-source test slices achieved **95.12%** on TrashNet (`n=369`) and **97.58%** on Garbage12 (`n=620`). Temperature calibration fit on `val` reduced test ECE from `0.0711` to `0.0114`.
- **Unseen External Real-World Benchmark**: On 600 unseen images (`100` per class from `garbage12b.zip`, excluding all `5,588` train/val MD5 hashes), accuracy jumped from **85.0%** (prior MobileNetV2) to **96.00%** (`96.00%` macro F1), lifting Cardboard from `68% -> 98%` and Glass from `78% -> 96%`.
- **Historical Baseline Reference**: The prior 4-block custom CNN trained from scratch scored `46.56%` accuracy on the initial TrashNet-only test split.

---

## 🛠️ Tech Stack

- **Deep Learning / Computer Vision**: TensorFlow 2.21 / Keras (`EfficientNetV2B0`, 6.25M params, `25.97 MB` optimizer-stripped `.keras`), OpenCV (`opencv-python`), Pillow, NumPy, SciPy, Scikit-learn.
- **Backend / Web Framework**: Python 3.11+, Flask 3.1, SQLite 3 (WAL mode).
- **Frontend**: Semantic HTML5, CSS3 (custom responsive design system, CSS variables), Vanilla JavaScript (no heavy frontend frameworks required).
- **Testing & Verification**: Pytest, Playwright (end-to-end browser tests across viewports).
- **Containerization & Deployment**: Docker (multi-stage Python 3.13-slim), Gunicorn.

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- Python 3.11 to 3.13 installed.
- Git (optional).

### 2. Setup Virtual Environment
```bash
# Navigate to the project directory
cd EcoSort-AI

# Create a virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (cmd):
.venv\Scripts\activate.bat
# Linux / macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

### 4. Run the Application
```bash
python app.py
```
Open your browser at **`http://127.0.0.1:5000`** (or the port displayed in terminal).

---

## 🧪 Running Tests

The test suite contains **85 tests** covering database operations, dataset deduplication/audit integrity, preprocessing & TTA view generation, ML inference calibration, API endpoints, upload validation, security headers, rate limiting, and full Playwright end-to-end browser flows:

```bash
# Run unit and integration tests (fast, cross-platform)
python -m pytest --ignore=tests/e2e -v

# Install Chromium once if running Playwright E2E tests for the first time
python -m playwright install chromium

# Run browser E2E tests with Playwright (~35s)
python -m pytest tests/e2e -v

# Run the entire test suite
python -m pytest
```

---

## 🔄 Machine Learning Pipeline

### Data Preparation
The dataset was curated from **TrashNet** and **Garbage12** across all six categories, deduplicated with exact MD5 matching plus perceptual `dHash64` + `32×32 RGB MAD` clustering (removing `2,381` exact duplicates and `8` near-duplicates with zero cross-split leakage verified by `scripts/audit_dataset.py`), and split into standardized 224×224 RGB inputs using a stratified **70% train / 15% val / 15% test** partition (`6,577` total images):
- `train`: 4,599 images
- `val`: 989 images
- `test`: 989 images

To re-run data ingestion, deduplication, and integrity auditing:
```bash
python ml/prepare_data.py
python scripts/audit_dataset.py
```

### Model Training
Training runs two stages with augmentation (flips, 12% rotation, zoom, translation, contrast, brightness), MixUp (`alpha=0.12`), label smoothing (`0.05`), and balanced class weights:
1. **Feature Extraction**: Trains the `LayerNormalization -> Dropout(0.30) -> Dense(256, swish, L2) -> Dropout(0.20) -> Dense(6, softmax)` head on a frozen `EfficientNetV2B0` base with `AdamW` (`1e-3`, `6 epochs`, `95.05%` val accuracy).
2. **Deep Fine-Tuning**: Unfreezes the top 75% of backbone layers (preserving frozen `BatchNormalization` stability) with `AdamW` (`weight_decay=1e-4`) and `CosineDecay` (`2e-4`), peaking at **`97.37%` validation accuracy** (Epoch 10) before optimizer-stripped export (`25.97 MB`).

To re-train:
```bash
python ml/train.py --backbone efficientnetv2-b0 --head-epochs 6 --finetune-epochs 16
```

### Model Evaluation & Diagnostics
Evaluates single-view and 4-view TTA predictions, fits temperature calibration (`T`) on `val` only, computes ECE + 1,000-resample 95% bootstrap confidence intervals, updates `ml/model/metrics.json` and `ml/model/model_meta.json`, and exports confusion matrix and loss/accuracy curves:
```bash
python ml/evaluate.py
python scripts/diagnose_real_world.py --samples 100
```

---

## 📡 REST API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Healthcheck reporting database status, model status, and error state. |
| `/api/predict` | `POST` | Upload file (`multipart/form-data`) or base64 frame (`application/json`). Returns category, confidence, top-3 predictions, recommendations, and Grad-CAM heatmap data URL. |
| `/api/history` | `GET` | Retrieve classification history. Optional query parameter `?category=<name>`. |
| `/api/history/<id>` | `DELETE` | Delete single prediction item and associated preview image. |
| `/api/history` | `DELETE` | Clear all predictions and delete stored preview images. |
| `/api/stats` | `GET` | Aggregated sorting statistics (total items, most frequent category). |

---

## 🐳 Docker Deployment

Build and run the production container:
```bash
# Build the Docker image
docker build -t ecosort-ai .

# Run container with persistent storage
docker run -d -p 8080:8080 -v ecosort_data:/data --name ecosort ecosort-ai
```
Visit `http://localhost:8080`.

---

## 📁 Project Directory Layout

```
EcoSort-AI/
├── app.py                      # Flask application factory, routes & API endpoints
├── config.py                   # Centralized application configuration
├── Dockerfile                  # Production container configuration
├── gunicorn.conf.py            # Production WSGI server settings
├── Procfile                    # Cloud process definition (Heroku / Render)
├── requirements.txt            # Production runtime dependencies
├── requirements-dev.txt        # Development and testing dependencies
├── pytest.ini                  # Pytest configuration & markers
├── database/
│   ├── db.py                   # SQLite data access layer
│   ├── schema.sql              # Database schema & seeded recommendations
│   └── ecosort.db              # SQLite database file (created at runtime)
├── ml/
│   ├── model/                  # Model weights (ecosort_model.keras, metrics.json)
│   ├── prepare_data.py         # Dataset preparation & split script
│   ├── preprocess.py           # Shared image preprocessing & validation logic
│   ├── train.py                # EfficientNetV2/MobileNetV2 transfer learning pipeline
│   ├── evaluate.py             # Held-out TTA evaluation, val calibration, and CIs
│   ├── predict.py              # @tf.function inference, 4-view TTA & calibration
│   └── gradcam.py              # Grad-CAM heatmap generation
├── scripts/
│   ├── audit_dataset.py        # Dataset integrity & cross-split leakage verifier
│   ├── capture_screenshots.py  # Responsive Playwright screenshot utility
│   └── diagnose_real_world.py  # Leak-free external ZIP dataset diagnostic CLI
├── static/
│   ├── css/styles.css          # Design system & responsive styles
│   ├── fonts/                  # Self-hosted WOFF2 web fonts (Sora & Inter)
│   ├── img/                    # Icons, logo, confusion matrix, curves
│   └── js/                     # Modular frontend logic (main, classify, history, learn)
├── templates/                  # Jinja2 HTML templates (home, classify, history, etc.)
├── tests/                      # Unit, API, database, ML service, and Playwright e2e tests
└── screenshots/                # Responsive screenshots (375px, 768px, 1440px)
```

---

## 📜 Academic Integrity & Project Credit
This project was developed for **Emerging Technologies: A Primer (22ETP58)**. All metrics and evaluation outputs presented in this repository are from actual test runs on held-out data.
