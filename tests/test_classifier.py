import pytest

from src.classifier import NewsClassifier
from src.pipeline import build_pipeline

DOCS = ["maç gol taraftar kulüp", "gol maç hakem futbolcu",
        "banka faiz kredi enflasyon", "faiz borsa banka dolar"]
LABELS = ["spor", "spor", "ekonomi", "ekonomi"]


def _toy_classifier():
    return NewsClassifier(build_pipeline("linear").fit(DOCS, LABELS))


def test_predict_returns_label_and_sorted_scores():
    label, scores = _toy_classifier().predict("Dün akşamki maçta iki gol atıldı!")
    assert label == "spor"
    assert scores.index[0] == "spor" and list(scores) == sorted(scores, reverse=True)


def test_predict_rejects_text_empty_after_preprocessing():
    with pytest.raises(ValueError):
        _toy_classifier().predict("ve 123 !!!")


def test_load_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="main.py"):
        NewsClassifier.load(tmp_path / "yok.joblib")
