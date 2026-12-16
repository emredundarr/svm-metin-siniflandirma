"""Türkçe metin ön işleme: RegEx temizliği, I/İ uyumlu küçük harf, stop-word, kök bulma.

Pipeline'ın ilk adımıdır. Kaydedilen model ham metni alır, demo da bu sayede çalışır.
Bu adım veriden bir şey öğrenmez (fit boştur), bu yüzden test verisinden bilgi sızdıramaz.
"""
import re
from functools import lru_cache
from pathlib import Path

import snowballstemmer
from sklearn.base import BaseEstimator, TransformerMixin

URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Küçük harfe çevirdikten sonra Türkçe harfler dışındaki her şey (rakam, noktalama) boşluk olur.
# '_' korunur: TTC4900 çok kelimeli özel isimleri 'koray_aydın' gibi birleştirerek verir.
NON_LETTER_RE = re.compile(r"[^a-zçğıöşüâîû_\s]")

STOPWORDS = frozenset(
    (Path(__file__).with_name("stopwords_tr.txt")).read_text(encoding="utf-8").split()
)
_stemmer = snowballstemmer.stemmer("turkish")


def turkish_lower(text: str) -> str:
    """Python'un lower() fonksiyonu 'I'yı 'i' yapar; Türkçede 'ı' olmalı. 'İ' de 'i' olmalı."""
    return text.replace("I", "ı").replace("İ", "i").lower()


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    return _stemmer.stemWord(word)


@lru_cache(maxsize=None)
def clean(text: str) -> str:
    """Tek bir dokümanı temizler. Önbellek, Grid Search'te aynı metnin tekrar işlenmesini önler."""
    text = URL_RE.sub(" ", turkish_lower(text))
    text = NON_LETTER_RE.sub(" ", text)
    return " ".join(
        w if "_" in w else stem(w)  # özel isim öbekleri köke indirgenmez
        for w in text.split()
        if len(w) > 1 and w not in STOPWORDS
    )


class TurkishPreprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean(str(doc)) for doc in X]
