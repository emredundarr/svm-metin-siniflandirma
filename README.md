# Linear vs. RBF SVM ile Türkçe Haber Sınıflandırma

Türkçe haber metinlerini 7 kategoriye (siyaset, dünya, ekonomi, kültür, sağlık, spor, teknoloji) ayıran
ve Linear SVM ile RBF çekirdekli SVM'i doğruluk, süre ve bellek açısından karşılaştıran proje
(Proje 5.3). Ön işleme, TF-IDF, MI/χ² özellik seçimi ve SVM tek bir scikit-learn `Pipeline` içindedir.
Yapıştırılan bir metnin kategorisini gösteren bir demo ekranı da vardır.

**Hazırlayan:** Emre Dündar · **Teknik rapor:** [RAPOR.md](RAPOR.md)

## Ön Koşullar

- **Python:** `3.10` veya üzeri (Python 3.12.10 ve 3.15.2 ile test edildi)
- **Git:** Depoyu klonlamak için kurulu olmalıdır
- **İnternet bağlantısı:** Paketler ve veri seti (yaklaşık 5,5 MB) ilk kurulumda indirilir
- **Ek Sistem Bağımlılıkları:** Yok

## Kurulum

1. Depoyu klonlayın ve proje dizinine girin:
   ```bash
   git clone https://github.com/emredundarr/svm-metin-siniflandirma.git
   cd svm-metin-siniflandirma
   ```

2. Sanal ortam oluşturun ve aktifleştirin:
   ```bash
   python -m venv .venv
   ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
     PowerShell betik çalıştırmayı engellerse önce şu komutu verin (yalnızca açık pencereyi etkiler):
     `Set-ExecutionPolicy -Scope Process Bypass`

3. Gerekli Python paketlerini yükleyin:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Ortam değişkenleri: Gerekmez. Proje API anahtarı veya `.env` dosyası kullanmaz.

## Veri ve Model Hazırlığı

- **Veri:** Elle bir şey yapmanız gerekmez. `python main.py` ilk çalıştığında TTC4900 veri setini
  Hugging Face'ten (`savasy/ttc4900`) indirir ve `data/ttc4900.parquet` olarak kaydeder. Otomatik indirme
  çalışmazsa [dosyayı elle indirip](https://huggingface.co/api/datasets/savasy/ttc4900/parquet/ttc4900/train/0.parquet)
  aynı yola koyabilirsiniz. Lisansı belirtilmediği için veri bu depoya eklenmemiştir.
- **Model:** Depoda bulunmaz. `python main.py` modeli eğitir ve `results/model.joblib` olarak kaydeder.

## Çalıştırma

1. Bütün deneyleri çalıştırın (8 çekirdekli bir Windows bilgisayarda yaklaşık 10 dakika):
   ```bash
   python main.py
   ```
   Beklenen çıktı:
   - Konsolda `D0` ile `D6` arasındaki deney satırları, en sonda `Bitti. Sonuçlar: ...` mesajı
   - Test setinde Macro-F1: Linear SVM ≈ 0,918, RBF SVM ≈ 0,917
   - `results/` klasöründe tablolar (CSV), grafikler (PNG), `ozet.json` ve `model.joblib`

2. Demo ekranını açın (önce `main.py` çalışmış olmalıdır):
   ```bash
   streamlit run app.py
   ```
   Beklenen çıktı: `http://localhost:8501` adresinde açılan sayfa. Bir haber metni yapıştırıp
   **Sınıflandır** düğmesine basınca kategori ve sınıf puanları görünür.

   ![Demo ekranı](docs/demo_ekrani.png)

3. İsteğe bağlı, birim testleri:
   ```bash
   python -m pytest
   ```
   Beklenen çıktı: `15 passed`

## Proje Yapısı

```text
svm-metin-siniflandirma/
├── README.md
├── RAPOR.md                  # teknik rapor
├── requirements.txt
├── .gitignore
├── main.py                   # tüm deneyleri çalıştıran ana dosya
├── app.py                    # Streamlit demo ekranı
├── src/
│   ├── config.py             # seed (42), yollar, C/γ/K listeleri
│   ├── data.py               # veri indirme ve yükleme
│   ├── preprocess.py         # TurkishPreprocessor: RegEx, I/İ, stop-word, kök bulma
│   ├── stopwords_tr.txt      # Türkçe stop-word listesi
│   ├── feature_selection.py  # MI ve χ² puanları
│   ├── pipeline.py           # ön işleme -> TF-IDF -> SelectKBest -> SVM
│   ├── evaluate.py           # metrikler, süre/bellek, McNemar, grafikler
│   ├── experiments.py        # SVMExperiment: D0-D6 deneyleri
│   └── classifier.py         # NewsClassifier: kayıtlı modelle tahmin
├── tests/                    # birim testleri
├── docs/                     # demo ekran görüntüsü
├── results/                  # deney tabloları ve grafikleri
└── data/                     # main.py tarafından oluşturulur (depoda yok)
```
