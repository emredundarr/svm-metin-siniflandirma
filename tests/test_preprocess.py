import numpy as np
from scipy.sparse import csr_matrix

from src.evaluate import mcnemar
from src.feature_selection import chi2_from_counts, chi2_score, mi_from_counts
from src.preprocess import clean, turkish_lower


def test_turkish_lower_dotted_dotless_i():
    assert turkish_lower("IŞIK İSTANBUL") == "ışık istanbul"


def test_clean_removes_url_digits_punctuation_and_stopwords():
    out = clean("Ve 2024'te https://ornek.com adresinde, Ankara'da toplantı!")
    assert "http" not in out and "2024" not in out and "," not in out
    assert "ve" not in out.split() and "da" not in out.split()
    assert "ankar" in out.split()  # Snowball kökü


def test_named_entity_with_underscore_kept():
    assert clean("koray_aydın konuştu").split()[0] == "koray_aydın"


def test_iir_book_example_export_poultry():
    # IIR Örnek 13.3 ve 13.4: 'export' terimi, 'poultry' sınıfı
    counts = (49, 27652, 141, 774106)
    assert abs(mi_from_counts(*counts) - 0.0001105) < 1e-6
    assert abs(chi2_from_counts(*counts) - 284) < 1


def test_mcnemar_counts_and_significance():
    y = np.array(["a"] * 20)
    r = mcnemar(y, y, np.array(["a"] * 10 + ["b"] * 10))  # B, 10 dokümanda yanılıyor
    assert (r["yalniz_a_dogru"], r["yalniz_b_dogru"]) == (10, 0)
    assert r["p_degeri"] < 0.01


def test_chi2_score_ranks_class_specific_term_first():
    # terim0 yalnızca sınıf 1'de, terim1 her dokümanda geçiyor
    X = csr_matrix(np.array([[0, 1], [0, 1], [1, 1], [1, 1]]))
    scores = chi2_score(X, np.array([0, 0, 1, 1]))
    assert scores[0] > scores[1]
