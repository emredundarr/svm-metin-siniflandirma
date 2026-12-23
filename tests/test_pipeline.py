import pandas as pd
import pytest

from src import data
from src.pipeline import build_pipeline

DOCS = ["maç gol taraftar kulüp", "gol maç hakem futbolcu",
        "banka faiz kredi enflasyon", "faiz borsa banka dolar"]
LABELS = ["spor", "spor", "ekonomi", "ekonomi"]


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
@pytest.mark.parametrize("selector", ["mi", "chi2"])
def test_pipeline_selects_k_features(kernel, selector):
    pipe = build_pipeline(kernel, selector=selector, k=3).fit(DOCS, LABELS)
    assert pipe.named_steps["svm"].n_features_in_ == 3
    assert pipe.predict(["maç gol"])[0] == "spor"


def test_no_leakage_from_test_documents():
    pipe = build_pipeline("linear").fit(DOCS, LABELS)
    before = dict(pipe.named_steps["tfidf"].vocabulary_)
    pipe.predict(["ameliyat hastane"])
    assert pipe.named_steps["tfidf"].vocabulary_ == before
    assert not any(t.startswith(("ameliyat", "hasta")) for t in before)


def test_unknown_category_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "veri.parquet"
    pd.DataFrame({"text": ["a", "b"], "category": [0, 99]}).to_parquet(path)
    monkeypatch.setattr(data, "DATA_FILE", path)
    with pytest.raises(ValueError, match="kategori"):
        data.load_data()
