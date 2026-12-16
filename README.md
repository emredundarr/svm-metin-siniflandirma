# Linear vs. RBF SVM ile Türkçe Haber Sınıflandırma (Proje 5.3)

TTC4900 Türkçe haber derlemi (7 kategori, 4900 haber) üzerinde Linear SVM (`LinearSVC`) ile
RBF çekirdekli SVM'i (`SVC(kernel="rbf")`) karşılaştıran proje. Ön işleme, TF-IDF, MI/χ² özellik
seçimi ve SVM tek bir scikit-learn `Pipeline` içindedir; test verisi eğitime sızmaz.
Ayrıntılı bulgular için: [RAPOR.md](RAPOR.md)

## Gereksinimler

- **Python 3.10 veya üstü** (Python 3.15.2 ile test edildi)
- İnternet bağlantısı (ilk çalıştırmada veri seti indirilir, yaklaşık 5,5 MB)
- Harici sistem bağımlılığı yoktur (Java vb. gerekmez). Ortam değişkeni veya API anahtarı
  kullanılmaz, bu yüzden `.env` dosyası gerekmez.

## Kurulum

```bash
git clone https://github.com/emredundarr/svm-metin-siniflandirma.git
cd svm-metin-siniflandirma
python -m venv .venv
```

Sanal ortamı etkinleştirin:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

Bağımlılıkları kurun:

```bash
pip install -r requirements.txt
```

## Veri

`python main.py` ilk çalıştırıldığında TTC4900 veri seti Hugging Face'ten
(`savasy/ttc4900`) otomatik olarak indirilir ve `data/ttc4900.parquet` olarak kaydedilir.
İnternet yoksa dosyayı şu adresten elle indirip aynı yola koyabilirsiniz:
<https://huggingface.co/api/datasets/savasy/ttc4900/parquet/ttc4900/train/0.parquet>

Veri setinin lisansı belirtilmediği için veri bu depoya eklenmemiştir.

## Çalıştırma

```bash
python main.py            # tüm deneyler; sonuçlar results/ klasörüne yazılır
python -m pytest          # birim testleri (ön işleme, MI/χ², McNemar, NewsClassifier)
streamlit run app.py      # demo ekranı (önce main.py çalışmış olmalı)
```

`main.py` tüm Grid Search ve özellik seçimi deneylerini çalıştırır. Süre bilgisayara göre değişir
(8 çekirdekli bir Windows bilgisayarda yaklaşık 10 dakika; RBF Grid Search en uzun adımdır). Bittiğinde demo modeli `results/model.joblib` dosyasına kaydedilir.

## Klasör yapısı

```
main.py                 tüm deneyleri çalıştıran ana dosya
app.py                  Streamlit demo ekranı
src/config.py           seed (42), yollar, C/γ/K listeleri
src/data.py             veri indirme ve yükleme
src/preprocess.py       TurkishPreprocessor: RegEx, I/İ uyumlu küçük harf, stop-word, kök bulma
src/stopwords_tr.txt    Türkçe stop-word listesi
src/feature_selection.py  MI ve χ² puanları (IIR 13.5 tanımı)
src/pipeline.py         Ön işleme -> TF-IDF -> SelectKBest -> SVM Pipeline'ı
src/evaluate.py         metrikler, süre/bellek ölçümü, McNemar, grafikler
src/experiments.py      SVMExperiment sınıfı: D0-D6 deneyleri
src/classifier.py       NewsClassifier sınıfı: kayıtlı modelle tahmin (demo kullanır)
tests/                  birim testleri
results/                deney tabloları (CSV), grafikler (PNG), ozet.json
RAPOR.md                teknik rapor
```
