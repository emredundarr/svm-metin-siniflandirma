"""Ön işleme -> TF-IDF -> özellik seçimi -> SVM adımlarını tek bir Pipeline'da birleştirir.

Pipeline, GridSearchCV/cross_validate içinde her katta yeniden eğitilir. Böylece TF-IDF
sözlüğü, IDF değerleri ve MI/χ² puanları yalnızca o katın eğitim kısmından öğrenilir.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC

from src.config import SEED
from src.feature_selection import SCORE_FUNCS
from src.preprocess import TurkishPreprocessor


def make_selector(selector=None, k="all"):
    if k == "all" or selector is None:
        return "passthrough"  # Tüm Sözlük
    return SelectKBest(score_func=SCORE_FUNCS[selector], k=k)


def build_pipeline(kernel="linear", C=1.0, gamma="scale", selector=None, k="all",
                   class_weight=None) -> Pipeline:
    if kernel == "linear":
        svm = LinearSVC(C=C, class_weight=class_weight, max_iter=10000, random_state=SEED)
    elif kernel == "rbf":
        svm = SVC(kernel="rbf", C=C, gamma=gamma, class_weight=class_weight)
    else:
        raise ValueError(f"Bilinmeyen kernel: {kernel}")
    return Pipeline([
        ("prep", TurkishPreprocessor()),
        # sublinear_tf: 1 + log(tf), derste anlatılan logaritmik terim frekansı
        ("tfidf", TfidfVectorizer(sublinear_tf=True)),
        ("select", make_selector(selector, k)),
        ("svm", svm),
    ])
