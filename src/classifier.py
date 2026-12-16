"""Eğitilmiş modelle tahmin: NewsClassifier sınıfı (demo ekranı bunu kullanır)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_FILE
from src.preprocess import clean


class NewsClassifier:
    """Kaydedilmiş Pipeline'ı (ön işleme -> TF-IDF -> seçim -> SVM) saran tahmin sınıfı."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    @classmethod
    def load(cls, path=MODEL_FILE) -> "NewsClassifier":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model bulunamadı: {path.name}. Önce proje kökünde `python main.py` çalıştırın.")
        return cls(joblib.load(path))

    @property
    def model_name(self) -> str:
        return type(self.pipeline.named_steps["svm"]).__name__

    @property
    def n_features(self) -> int:
        return int(self.pipeline.named_steps["svm"].n_features_in_)

    @staticmethod
    def preprocess(text: str) -> str:
        """Modelin gördüğü metin."""
        return clean(text)

    def predict(self, text: str) -> tuple[str, pd.Series]:
        """Tahmin edilen kategori ve tüm sınıfların karar puanları (büyükten küçüğe)."""
        if not self.preprocess(text):
            raise ValueError("Ön işlemeden sonra hiç kelime kalmadı.")
        label = self.pipeline.predict([text])[0]
        raw = self.pipeline.decision_function([text])[0]
        if np.ndim(raw) == 0:  # iki sınıfta tek puan döner: pozitifse classes_[1]
            raw = [-raw, raw]
        scores = pd.Series(raw, index=self.pipeline.classes_)
        return label, scores.sort_values(ascending=False)
