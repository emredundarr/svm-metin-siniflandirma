"""Karşılıklı Bilgi I(U;C) ve Ki-Kare χ² özellik puanları.

Ders kitabındaki (Manning vd., IIR, Bölüm 13.5) 2x2 tablo tanımı kullanılır:
terimin dokümanda geçip geçmediği (U) ile dokümanın c sınıfında olup olmadığı (C).
  N11: c'de olup terimi içeren, N10: c dışında olup terimi içeren,
  N01: c'de olup terimi içermeyen, N00: ikisi de değil.
Çok sınıflı durumda terimin puanı, sınıflar arasındaki en yüksek puandır (max).
Bu fonksiyonlar SelectKBest(score_func=...) ile Pipeline içinde, yalnızca eğitim katında çalışır.
"""
import numpy as np


def _counts(X, y):
    """Her (sınıf, terim) için N11, N10, N01, N00 matrislerini döndürür (sınıf x terim)."""
    present = (X > 0).astype(np.float64)  # TF-IDF değeri değil, terimin varlığı sayılır
    classes = np.unique(y)
    Y = (np.asarray(y)[:, None] == classes[None, :]).astype(np.float64)  # doküman x sınıf
    N = present.shape[0]
    n11 = np.asarray((present.T @ Y).T)  # sınıf x terim
    df = np.asarray(present.sum(axis=0)).ravel()[None, :]  # terimin geçtiği doküman sayısı
    nc = Y.sum(axis=0)[:, None]  # sınıftaki doküman sayısı
    n10 = df - n11
    n01 = nc - n11
    n00 = N - n11 - n10 - n01
    return n11, n10, n01, n00


def mi_from_counts(n11, n10, n01, n00):
    n11, n10, n01, n00 = (np.asarray(a, dtype=np.float64) for a in (n11, n10, n01, n00))
    N = n11 + n10 + n01 + n00
    n1_, n0_ = n11 + n10, n01 + n00  # terim var / yok
    n_1, n_0 = n11 + n01, n10 + n00  # sınıf içi / dışı
    total = np.zeros_like(N)
    for nij, ni, nj in ((n11, n1_, n_1), (n10, n1_, n_0), (n01, n0_, n_1), (n00, n0_, n_0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            term = nij / N * np.log2(N * nij / (ni * nj))
        total += np.nan_to_num(term)  # 0·log0 = 0 kabul edilir
    return total


def chi2_from_counts(n11, n10, n01, n00):
    n11, n10, n01, n00 = (np.asarray(a, dtype=np.float64) for a in (n11, n10, n01, n00))
    N = n11 + n10 + n01 + n00
    num = N * (n11 * n00 - n10 * n01) ** 2
    den = (n11 + n01) * (n11 + n10) * (n10 + n00) * (n01 + n00)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(num / den)


def mi_score(X, y):
    return mi_from_counts(*_counts(X, y)).max(axis=0)


def chi2_score(X, y):
    return chi2_from_counts(*_counts(X, y)).max(axis=0)


SCORE_FUNCS = {"mi": mi_score, "chi2": chi2_score}
