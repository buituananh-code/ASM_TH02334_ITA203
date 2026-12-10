"""ML inference service loading the pre-trained scikit-learn Pipeline (.pkl)."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from app.config import get_settings
from app.logging_config import logger
from app.services.text_utils import normalize_text


class PriorityModelService:
    """Singleton-style wrapper around the pickled scikit-learn Pipeline."""

    def __init__(self, model_path: Path, metrics_path: Path) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self._pipeline = None
        self._metrics: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None or self.model_path.exists()

    def _ensure_loaded(self) -> None:
        if self._pipeline is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained ML model not found at {self.model_path}. Run `python ml/train_model.py` first."
                )
            self._pipeline = joblib.load(self.model_path)
            logger.info("Loaded ML pipeline from %s", self.model_path)

    def get_metrics(self) -> dict[str, Any]:
        if self._metrics is None and self.metrics_path.exists():
            self._metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        return self._metrics or {}

    def predict(self, product_description: str) -> dict[str, Any]:
        """Preprocess description and predict order priority + class probabilities."""
        self._ensure_loaded()
        assert self._pipeline is not None

        cleaned = normalize_text(product_description)
        input_text = cleaned if cleaned else product_description.lower().strip()

        predicted = str(self._pipeline.predict([input_text])[0])
        classes = [str(c) for c in self._pipeline.classes_]
        probs_raw = self._pipeline.predict_proba([input_text])[0]
        probabilities = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs_raw)}
        confidence = probabilities.get(predicted, max(probabilities.values()))

        metrics = self.get_metrics()
        model_name = metrics.get("selected_model", type(self._pipeline.named_steps["classifier"]).__name__)

        return {
            "product_description": product_description,
            "normalized_text": input_text,
            "predicted_priority": predicted,
            "confidence_score": round(float(confidence), 4),
            "probabilities": probabilities,
            "model_name": model_name,
        }


@lru_cache(maxsize=1)
def get_ml_service() -> PriorityModelService:
    settings = get_settings()
    return PriorityModelService(
        model_path=Path(settings.MODEL_PATH),
        metrics_path=Path(settings.METRICS_PATH),
    )
