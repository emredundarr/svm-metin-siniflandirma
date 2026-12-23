"""Projedeki tüm sabitler tek yerde: seed, yollar ve deney parametreleri."""
from pathlib import Path

SEED = 42

# Yollar proje köküne göre hesaplanır; yerel bilgisayar yolu yazılmaz.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_FILE = DATA_DIR / "ttc4900.parquet"
RESULTS_DIR = ROOT / "results"
MODEL_FILE = RESULTS_DIR / "model.joblib"

DATA_URL = (
    "https://huggingface.co/api/datasets/savasy/ttc4900/parquet/ttc4900/train/0.parquet"
)
# Parquet'te kategori 0..6 tamsayı olarak tutulur; sıra veri setinin kartından alındı.
LABELS = ["siyaset", "dunya", "ekonomi", "kultur", "saglik", "spor", "teknoloji"]
# Arayüzde gösterilen Türkçe yazımlar (veri setindeki etiketler Türkçe karakter içermez)
DISPLAY_NAMES = {"dunya": "dünya", "kultur": "kültür", "saglik": "sağlık"}

TEST_SIZE = 0.30
CV_FOLDS = 5
SCORING = "f1_macro"

# Proje_Listesi.pdf, Proje 5.3 (görev 2) ve ortak standartlar (K değerleri)
C_VALUES = [0.01, 0.1, 1, 10, 100]
GAMMA_VALUES = [0.001, 0.01, 0.1, 1]
K_VALUES = [100, 500, 1000, 5000, "all"]
SELECTORS = ["chi2", "mi"]

# class_weight deneyi: YALNIZCA eğitim setinde tutulacak oran (yapay dengesizlik).
# En büyük/en küçük sınıf oranı 10:1. Test seti hiç değiştirilmez.
IMBALANCE_KEEP = {
    "siyaset": 1.0,
    "dunya": 1.0,
    "ekonomi": 1.0,
    "kultur": 0.3,
    "saglik": 0.3,
    "spor": 0.1,
    "teknoloji": 0.1,
}
