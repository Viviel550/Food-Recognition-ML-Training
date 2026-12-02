"""Gotowy system: zdjęcie -> najbardziej prawdopodobne dania."""

from __future__ import annotations

import joblib
import numpy as np

from . import config, data
from .foodnet import FoodNetEstimator


class FoodRecognizer:
    """Łączy wytrenowaną sieć z nazwami dań i przetwarzaniem obrazów."""

    def __init__(
        self, estimator: FoodNetEstimator, dish_names, img_size: int = config.IMG_SIZE
    ):
        self.estimator = estimator
        self.dish_names = list(dish_names)
        self.img_size = img_size

    def predict(self, images, top_k: int = 3) -> list[dict]:
        """`images`: lista ścieżek lub obiektów PIL.Image. Zwraca dla każdego top_k dań z prawdopodobieństwami."""
        X = np.stack([data.to_array(im, self.img_size) for im in images])
        D = self.estimator.predict_proba(X)
        results = []
        for d in D:
            top = np.argsort(-d)[:top_k]
            results.append({"dish": [(self.dish_names[j], float(d[j])) for j in top]})
        return results

    def save(self, path) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> FoodRecognizer:
        return joblib.load(path)
