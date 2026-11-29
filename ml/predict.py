"""Model loading and inference for EcoSort AI.

The Keras model is loaded exactly once when the Flask app starts. Inference
is serialised with a lock because a single Keras model is not guaranteed to
be thread-safe.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from database.db import CLASS_DISPLAY, CLASS_NAMES
from ml.preprocess import IMAGE_SIZE, build_tta_views, preprocess_image

logger = logging.getLogger(__name__)

TIP_LIST = [
    "Use bright, even light and avoid harsh shadows.",
    "Photograph one item only, without a cluttered background.",
    "Move closer so the item fills most of the frame.",
    "Avoid blurry photos and heavy filters.",
]


def confidence_label(confidence: float) -> str:
    """Plain-language confidence bands used by the UI."""
    if confidence >= 0.80:
        return "High confidence"
    if confidence >= 0.60:
        return "Medium confidence"
    return "Low confidence"


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling in log-probability space."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(temperature) or temperature <= 0 or abs(temperature - 1.0) < 1e-6:
        total = np.sum(probs, axis=-1, keepdims=True)
        return np.divide(probs, total, out=np.zeros_like(probs), where=total > 0)
    clipped = np.clip(probs, 1e-12, 1.0)
    scaled_logits = np.log(clipped) / float(temperature)
    scaled_logits -= np.max(scaled_logits, axis=-1, keepdims=True)
    exp_scores = np.exp(scaled_logits)
    return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)


class ModelService:
    """Holds the trained model and class list for the lifetime of the app."""

    def __init__(self, model_path: str, class_names_path: str):
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.model = None
        self.class_names: list[str] = []
        self.load_error: str | None = None
        self.demo = True
        self.meta: dict = {}
        self.grad_model = None
        self.gradcam_error: str | None = None
        self.input_size: tuple[int, int] = IMAGE_SIZE
        self.tta_enabled: bool = False
        self.temperature: float = 1.0
        self.uncertain_threshold: float | None = None
        self.backbone: str = "mobilenetv2"
        self._infer_fn = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """Load the model and class names, recording a friendly error on failure."""
        if not self.model_path.exists():
            self.load_error = (
                "The AI model file is missing. Add ml/model/ecosort_model.keras "
                "and restart the app. See README.md for the training steps."
            )
            logger.warning("Model file not found: %s", self.model_path)
            return
        if not self.class_names_path.exists():
            self.load_error = (
                "The class names file is missing. Add ml/model/class_names.json "
                "and restart the app."
            )
            logger.warning("Class names file not found: %s", self.class_names_path)
            return

        try:
            self.class_names = json.loads(
                self.class_names_path.read_text(encoding="utf-8")
            )
            if sorted(self.class_names) != sorted(CLASS_NAMES):
                raise ValueError(
                    "class_names.json does not match the six EcoSort classes."
                )

            # Importing TensorFlow is slow, so it happens only when the app boots.
            import tensorflow as tf

            self.model = tf.keras.models.load_model(
                self.model_path, compile=False, safe_mode=True
            )
            output_classes = int(self.model.output_shape[-1])
            if output_classes != len(self.class_names):
                raise ValueError(
                    "Model output size does not match class_names.json."
                )
            self.meta = self._load_meta()
            self.demo = bool(self.meta.get("demo", True))
            self.input_size = self._resolve_input_size()
            self.tta_enabled = bool(self.meta.get("tta_enabled", False))
            raw_temp = float(self.meta.get("temperature", 1.0) or 1.0)
            self.temperature = raw_temp if np.isfinite(raw_temp) and raw_temp > 0 else 1.0
            raw_threshold = self.meta.get("uncertain_threshold")
            self.uncertain_threshold = (
                float(raw_threshold) if raw_threshold is not None else None
            )
            self.backbone = str(
                self.meta.get("backbone")
                or self.meta.get("model_name")
                or "mobilenetv2"
            )
            self._prepare_infer_fn(tf)
            if self.demo:
                logger.warning("DEMO model loaded - metrics are not a real evaluation.")
            else:
                logger.info(
                    "Model loaded (%s, input=%sx%s, tta=%s, T=%.3f, demo=%s).",
                    self.backbone,
                    self.input_size[0],
                    self.input_size[1],
                    self.tta_enabled,
                    self.temperature,
                    self.demo,
                )
            self._prepare_gradcam()
            self.load_error = None
        except Exception as exc:  # noqa: BLE001 - startup must never crash the site
            self.model = None
            self._infer_fn = None
            self.load_error = (
                "The AI model couldn't be loaded. The file may be incomplete or "
                "from an incompatible TensorFlow version. Check the server log."
            )
            logger.exception("Failed to load model: %s", exc)

    def _load_meta(self) -> dict:
        meta_path = self.model_path.parent / "model_meta.json"
        if not meta_path.exists():
            return {"demo": True}
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"demo": True}

    def _resolve_input_size(self) -> tuple[int, int]:
        shape = getattr(self.model, "input_shape", None)
        if shape and len(shape) == 4 and shape[1] and shape[2]:
            return (int(shape[2]), int(shape[1]))
        meta_size = self.meta.get("input_size")
        if isinstance(meta_size, (list, tuple)) and len(meta_size) == 2:
            return (int(meta_size[0]), int(meta_size[1]))
        return IMAGE_SIZE

    def _prepare_infer_fn(self, tf) -> None:
        width, height = self.input_size
        signature = [tf.TensorSpec(shape=[None, height, width, 3], dtype=tf.float32)]

        @tf.function(input_signature=signature, reduce_retracing=True)
        def _forward(batch_tensor):
            return self.model(batch_tensor, training=False)

        self._infer_fn = _forward
        warm_n = 4 if self.tta_enabled else 1
        _ = self._infer_fn(tf.zeros((warm_n, height, width, 3), dtype=tf.float32))

    def _prepare_gradcam(self) -> None:
        """Build the explanation graph once, without blocking predictions on it."""
        try:
            from ml.gradcam import build_grad_model

            self.grad_model = build_grad_model(
                self.model, self.meta.get("gradcam_layer")
            )
            logger.info("Grad-CAM graph ready.")
        except Exception as exc:  # noqa: BLE001
            self.grad_model = None
            self.gradcam_error = str(exc)
            logger.warning("Grad-CAM is unavailable: %s", exc)

    def _run_batch(self, batch: np.ndarray) -> np.ndarray:
        with self._lock:
            if self._infer_fn is not None:
                import tensorflow as tf

                tensor = tf.convert_to_tensor(batch, dtype=tf.float32)
                return self._infer_fn(tensor).numpy()
            return np.asarray(self.model.predict(batch, verbose=0), dtype=np.float32)

    def explain(self, image_array, category: str) -> str | None:
        """Return a Grad-CAM overlay for the predicted category, if available."""
        if self.grad_model is None or category not in self.class_names:
            return None
        from ml.gradcam import generate_gradcam

        with self._lock:
            return generate_gradcam(
                self.grad_model, image_array, self.class_names.index(category)
            )

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def predict(self, source, top_k: int = 3) -> dict:
        """Classify an image and return the top-k probabilities."""
        if not self.loaded:
            raise RuntimeError(self.load_error or "The AI model is not available.")

        started = time.perf_counter()
        image = preprocess_image(source, size=self.input_size)
        batch = (
            build_tta_views(image)
            if self.tta_enabled
            else np.expand_dims(image, axis=0)
        )
        view_probs = self._run_batch(batch)
        probabilities = apply_temperature(np.mean(view_probs, axis=0), self.temperature)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        order = np.argsort(probabilities)[::-1][:top_k]
        top_predictions = [
            {
                "category": self.class_names[int(index)],
                "display_name": CLASS_DISPLAY.get(
                    self.class_names[int(index)], self.class_names[int(index)].title()
                ),
                "confidence": round(float(probabilities[int(index)]), 4),
            }
            for index in order
        ]
        best = top_predictions[0]
        return {
            "category": best["category"],
            "display_name": best["display_name"],
            "confidence": best["confidence"],
            "top_predictions": top_predictions,
            "all_probabilities": {
                name: float(probabilities[i])
                for i, name in enumerate(self.class_names)
            },
            "image_array": image,
            "tta": self.tta_enabled,
            "latency_ms": latency_ms,
        }
