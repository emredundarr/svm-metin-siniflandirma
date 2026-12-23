"""TTC4900 verisini indirir (yoksa) ve DataFrame olarak yükler."""
import urllib.request

import pandas as pd

from src.config import DATA_DIR, DATA_FILE, DATA_URL, LABELS


def download_data() -> None:
    if DATA_FILE.exists():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DATA_FILE.with_suffix(".part")
    print(f"Veri indiriliyor: {DATA_URL}")
    try:
        urllib.request.urlretrieve(DATA_URL, tmp)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"Veri indirilemedi ({e}). Dosyayı elle indirip {DATA_FILE} olarak kaydedin."
        )
    tmp.replace(DATA_FILE)  # yarım kalan indirme asıl dosya sanılmasın


def load_data() -> pd.DataFrame:
    download_data()
    df = pd.read_parquet(DATA_FILE).dropna(subset=["text", "category"])
    if pd.api.types.is_integer_dtype(df["category"]):
        df["category"] = df["category"].map(dict(enumerate(LABELS)))
    unknown = set(df["category"]) - set(LABELS)  # tanınmayan tamsayı etiket burada NaN olur
    if unknown:
        raise ValueError(f"Beklenmeyen kategori etiketi: {unknown}")
    return df[["text", "category"]].reset_index(drop=True)
