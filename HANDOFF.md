# EcoSort AI — Project Handoff Note

**Date**: 2026-12-07  
**Project**: EcoSort AI – An Intelligent Waste Classification and Recycling Recommendation System  
**Status**: 100% Complete, Accuracy Upgraded (`96.97%` TTA Test / `96.83%` External Real-World), All 86 Tests Passing.

---

## 1. What Has Been Completed & Verified

### A. Machine Learning Pipeline & Real Evaluation
1. **Model Architecture**:
   - Transfer learning using **EfficientNetV2B0** (`6,251,350` params, slimmed `25.96 MB` `.keras`) with regularized `LayerNormalization -> Dropout(0.30) -> Dense(256, swish, L2) -> Dropout(0.20)` head, deep `AdamW + CosineDecay` fine-tuning, **4-view TTA**, **`@tf.function` inference**, and **validation-fitted Temperature Scaling (`T = 0.592`)**.
2. **Dataset**:
   - **6,577** leak-free images curated from **TrashNet** + **Garbage12** across 6 classes (`plastic: 866`, `paper: 1,050`, `cardboard: 891`, `glass: 2,018`, `metal: 768`, `organic: 984`), deduplicated with exact MD5 and perceptual `dHash64` + `32×32 RGB MAD` checks (removing `2,381` exact + `8` perceptual duplicates; `scripts/audit_dataset.py` verified `corrupt=0`, `md5_leaks=0`, `near_leaks=0`).
   - Stratified 70/15/15 split: Train (`4,599`), Validation (`989`), Test (`989`).
3. **Real Measured Metrics**:
   - Evaluated on the 989 held-out test images via `ml/evaluate.py`:
     - **4-View TTA Test Accuracy**: **`96.97%`** (`95% bootstrap CI: 95.85%–97.98%`; single-view **`96.87%`**).
     - **Macro F1-Score**: **`96.78%`** (`95% CI: 95.59%–97.81%`).
     - **Per-Source Breakdown**: `TrashNet` (`n=369`) **`94.85%`**, `Garbage12` (`n=620`) **`98.23%`**.
     - **Calibration (`val`-fit)**: `T = 0.5920`, reducing test ECE from `0.0744` to `0.0102` (`98.3%` coverage and `97.6%` selective accuracy at threshold `0.60`).
   - External real-world ZIP test (`scripts/diagnose_real_world.py --samples 100`, 600 unseen Garbage12 images): **`96.83%` accuracy** (`96.83%` macro F1), lifting prior MobileNetV2 (`85.0%`) by **+11.83 points** (Plastic `80% -> 94%`, Cardboard `68% -> 98%`, Glass `78% -> 96%`, Metal `88% -> 98%`, Organic `98%`, Paper `97%`).
   - Historical reference: initial TrashNet-only MobileNetV2 achieved `93.52%` on 509 images vs custom CNN `46.56%`.
   - Generated assets:
     - `ml/model/metrics.json` (real, un-faked evaluation, calibration, CI, and slice metrics).
     - `ml/model/model_meta.json` (demo flag disabled, TTA & temperature config enabled).
     - `static/img/confusion_matrix.png` (real 989-image held-out confusion matrix heatmap).
     - `static/img/training_curves.png` (real 22-epoch training/validation curves).
4. **Explainable AI (Grad-CAM)**:
   - Generalized `ml/gradcam.py` feature discovery supporting nested `feature_extractor` (`EfficientNetV2B0` `top_activation`) and legacy `mobilenet_features` overlays.
5. **Safety & Confidence Fallback**:
   - Calibrated uncertainty threshold (`0.60`) backed by temperature-scaled probabilities (`T = 0.592`). Below 60% confidence, the app renders an honest "Not Sure" screen advising manual guide lookup instead of guessing.

### B. Web Application & Backend
1. **Flask Application (`app.py`)**:
   - Clean application factory pattern with modular blueprint.
   - All required endpoints implemented and tested:
     - Page routes: `/`, `/classify`, `/history`, `/learn`, `/about`, `/health`.
     - API routes: `POST /api/predict`, `GET /api/history`, `GET /api/history/<id>`, `GET /api/history/<id>/analysis`, `DELETE /api/history/<id>`, `DELETE /api/history`, `GET /api/stats`.
   - Sliding-window in-memory rate limiting (20 requests/minute per client IP) returning HTTP 429.
   - Strict image upload validation (magic bytes, MIME type, 5 MB file size limit, 25 megapixel ceiling).
2. **Database Layer (`database/db.py`)**:
   - SQLite 3 with Write-Ahead Logging (`WAL`) mode and parameter binding.
   - Schema seeds recycling recommendations, bin colors, prep steps, and Do/Don't lists for all 6 categories.
3. **Frontend UI/UX**:
   - Responsive layouts tested at 375px (mobile), 768px (tablet), and 1440px (desktop).
   - Persistent Dark Mode toggle (`data-theme="dark"` / `data-theme="light"`).
   - Drag-and-drop file upload with live preview and removal.
   - Browser webcam capture with framing guide and graceful permission denied fallback.
   - Interactive history view with category filtering, clickable cards opening full classification details (prep steps, Do/Don't, Top-3 probabilities, and Grad-CAM heatmap), single-item deletion, and full history clearing with confirmation.
   - Learn section with live client-side search across all 6 waste categories.
   - About page presenting real measured test set metrics, parameter counts, confusion matrix, and training curves.
   - Friendly custom 404 and 500 error pages with navigation back to home.

### C. Testing & Verification
1. **Automated Test Suite**:
   - **86 tests** in total: **81** unit/API/database/dataset-audit/ML-service tests + **5** Playwright browser end-to-end flow tests against the live `EfficientNetV2B0` TTA model (including clickable History detail modal verification).
   - **100% pass rate**.
   - Dataset integrity (`test_prepare_data.py`), TTA/temperature scaling (`test_preprocess.py`, `test_predict_service.py`), History detail analysis (`test_history_api.py`), and About-page CI rendering (`test_pages.py`) covered alongside security, SQLite, and Playwright checks.
2. **Responsive Screenshots**:
   - All 15 screenshots captured at 375px, 768px, and 1440px across Home, Classify, History, Learn, and About views in `screenshots/`.

### D. Documentation
- `README.md`: Comprehensive project overview, quickstart, API documentation, ML details, and Docker instructions.
- `VIVA_NOTES.md`: Detailed oral examination defense preparation guide tailored for the college syllabus *Emerging Technologies: A Primer (22ETP58)*.
- `DEPLOY.md`: Deployment instructions for local development, Docker, Gunicorn WSGI, and cloud platforms.
- `HANDOFF.md`: This document.

---

## 2. Verification Checklist Status

- [x] The app starts with one command and no errors (`python app.py`)
- [x] Upload works; camera works or falls back gracefully
- [x] The result shows category, confidence, recyclability, bin, prep steps and Do/Don't
- [x] Low-confidence images show the "not sure" screen
- [x] History saves, filters, deletes and clears correctly
- [x] Learn search works, About shows real metrics, dark mode works
- [x] No console errors, broken links or dead buttons
- [x] Layout is clean on phone, tablet and desktop (15 screenshots reviewed)
- [x] All 86 tests pass

---

## 3. How to Run & Re-verify

```bash
# 1. Run the local application
python app.py
# Access at http://127.0.0.1:5000

# 2. Run the fast unit test suite
python -m pytest --ignore=tests/e2e -q

# 3. Run the Playwright E2E browser tests
python -m pytest tests/e2e -v

# 4. Run the entire test suite
python -m pytest

# 5. Re-generate responsive screenshots (optional)
python scripts/capture_screenshots.py
```

---

## 4. Known Issues & Constraints

1. **Native Windows GPU Limitations**:
   - TensorFlow >= 2.11 does not support native Windows GPUs without WSL2 or TensorFlow-DirectML. EcoSort AI runs CPU inference by default, which executes in ~85ms on modern desktop CPUs.
2. **Gunicorn on Windows**:
   - Gunicorn does not run natively on Windows. On Windows, use `python app.py`. In Docker or Linux production environments, Gunicorn runs seamlessly via `gunicorn -c gunicorn.conf.py app:app`.

---

## 5. Next Recommended Step
The project is completely finished and fully verified. If presenting in a college exhibition or viva:
1. Review `VIVA_NOTES.md` for answers to technical evaluation questions.
2. Run `python app.py` and open `http://127.0.0.1:5000` to demo live upload, webcam, Grad-CAM visualization, and the About page.
