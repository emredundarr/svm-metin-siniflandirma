# Yüksek Boyutlu Metin Uzayında Destek Vektör Makineleri: Linear vs. RBF SVM

**Proje 5.3, Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği**  
**Hazırlayan:** Emre Dündar  
**GitHub:** <https://github.com/emredundarr/svm-metin-siniflandirma>  
**Veri:** TTC4900 Türkçe haber derlemi. Tüm sayılar `results/` klasöründeki dosyalardan alınmıştır.

---

## Özet

Bu çalışmada, 7 kategorili ve 4900 haberlik TTC4900 derlemi üzerinde Doğrusal (Linear) SVM ile RBF
çekirdekli SVM karşılaştırılmıştır. Ön işleme, TF-IDF, özellik seçimi (MI/χ²) ve sınıflandırıcı tek bir
Pipeline içinde kurulmuş, hiper-parametreler yalnızca eğitim setinde 5-Fold Grid Search ile seçilmiştir.
Test setinde Macro-F1 Linear SVM için 0,9180, RBF SVM için 0,9171'dir; fark istatistiksel olarak anlamlı
değildir (McNemar p = 0,85). Buna karşılık RBF SVM'in eğitimi 7,3 kat, tahmini 12,1 kat daha uzun
sürmüştür. Yapay olarak dengesizleştirilen eğitim setinde `class_weight='balanced'` Linear SVM'in
Macro-F1 değerini 0,8255'ten 0,8507'ye çıkarmış, RBF SVM'de ise anlamlı bir fark oluşturmamıştır. Bu
görev için Linear SVM önerilmektedir.

**Anahtar kelimeler:** metin sınıflandırma, destek vektör makineleri, RBF çekirdek, TF-IDF, özellik
seçimi, Türkçe

## 1. Amaç

Seyrek ve yüksek boyutlu TF-IDF uzayında Doğrusal (Linear) SVM ile RBF çekirdekli SVM şu açılardan
karşılaştırılmıştır: sınıflandırma başarımı, eğitim/test süresi ve bellek. Ek olarak:

- C ve γ hiper-parametreleri 5-Fold Grid Search ile ayarlanmıştır.
- MI ve χ² ile özellik sayısının (K) etkisi ölçülmüştür.
- Linear SVM ağırlıklarından sınıf başına en ayırt edici 15 terim çıkarılmıştır.
- `class_weight='balanced'` ayarının dengesiz veride Macro-F1'e katkısı test edilmiştir.

## 2. Teorik arka plan

**Problem tanımı.** X doküman uzayı, C = {c₁, …, c_J} önceden tanımlı sınıflar kümesidir. Bu projede
J = 7'dir: siyaset, dünya, ekonomi, kültür, sağlık, spor, teknoloji. Etiketli eğitim kümesi
D = {(d₁, c₁), …, (d_N, c_N)} kullanılarak denetimli öğrenme ile bir sınıflandırıcı
**γ : X → C** öğrenilir. Bu sınıflandırıcı, yeni bir dokümanı tek bir sınıfa eşler. (Raporun geri
kalanında γ, RBF çekirdeğinin parametresini gösterir.)

Her doküman d, TF-IDF ile M boyutlu bir vektöre (x ∈ ℝᴹ) dönüştürülür. Sınıflandırıcı bu vektör
üzerinde çalışır. Bu projede N = 3430 eğitim dokümanı vardır ve M ≈ 44,9 bin terimdir.

**TF-IDF.** t teriminin d dokümanındaki ağırlığı, terim frekansı tf(t,d) ve terimin geçtiği doküman
sayısı df(t) ile hesaplanır:

```
w(t,d) = (1 + ln tf(t,d)) · ( ln( (1+N) / (1+df(t)) ) + 1 ),     tf(t,d) > 0
```

Ardından her doküman vektörü kendi uzunluğuna bölünür (`‖x‖ = 1`). Böylece uzun haberler yalnızca uzun
oldukları için daha büyük değer almaz.

**Maksimum marjin.** SVM, sınıfları `wᵀx + b = 0` hiperdüzlemiyle ayırır. Marjin genişliği `2/‖w‖`'dir.
Yumuşak marjinli primal problem şöyledir:

```
min_{w,b,ξ}  ½‖w‖² + C Σ ξᵢ     kısıtlar:  yᵢ(wᵀxᵢ + b) ≥ 1 − ξᵢ,  ξᵢ ≥ 0
```

C büyüdükçe hatalar ağır cezalandırılır ve marjin daralır (aşırı öğrenme riski). C küçüldükçe marjin
genişler (eksik öğrenme riski).

Uygulamada `SVC` bu standart (hinge) kaybı kullanır. `LinearSVC` ise varsayılan olarak karesel hinge
kaybını (`C Σ ξᵢ²`) kullanır. Bu yüzden iki modelin C değerleri birebir aynı ölçekte değildir.

**Dual problem ve destek vektörleri.** Standart hinge kayıplı primal problem, her eğitim dokümanına
bir αᵢ katsayısı verilerek şöyle de yazılabilir:

```
max_α  Σ αᵢ − ½ Σᵢ Σⱼ αᵢ αⱼ yᵢ yⱼ K(xᵢ,xⱼ)     kısıtlar:  0 ≤ αᵢ ≤ C,  Σ αᵢyᵢ = 0
f(x) = Σ αᵢ yᵢ K(xᵢ,x) + b                     karar:     işaret(f(x))
```

Dokümanlar burada yalnızca K(xᵢ,xⱼ) üzerinden yer alır. Bu sayede çekirdek değiştirilerek, yüksek boyutlu
uzaya açıkça geçmeden doğrusal olmayan bir sınır öğrenilebilir (çekirdek hilesi). KKT koşullarına göre:

- αᵢ = 0: doküman doğru taraftadır ve marjinin dışındadır; modeli etkilemez.
- 0 < αᵢ < C: doküman tam marjin sınırındadır.
- αᵢ = C: doküman marjinin içindedir ya da yanlış sınıflandırılmıştır.

αᵢ > 0 olan dokümanlara **destek vektörü** denir. RBF modeli tahminde bunların hepsini kullanır. Linear
çekirdekte ise `w = Σ αᵢyᵢxᵢ` tek bir vektörde toplanır; bu yüzden tahmin çok daha ucuzdur.

**Çekirdekler.** Linear çekirdek `K(x,z) = xᵀz`, RBF çekirdek ise `K(x,z) = exp(−γ‖x−z‖²)` şeklindedir.
TF-IDF vektörleri L2 normalize olduğundan `‖x−z‖² = 2 − 2xᵀz` eşitliği geçerlidir. Bu yüzden:

```
K_RBF(x,z) = e^{−2γ} · e^{2γ·xᵀz}  ≈  e^{−2γ} (1 + 2γ·xᵀz)      (γ küçükken)
```

Sabit terim, SVM'in `Σαᵢyᵢ = 0` kısıtı nedeniyle karar fonksiyonundan düşer. Dolayısıyla küçük γ
değerlerinde RBF SVM, etkin cezası `C_eff ≈ 2γ·e^{−2γ}·C` olan bir **doğrusal** SVM gibi davranır.
Bu ilişki Bölüm 5.1'deki ısı haritasını açıklamaktadır.

**Çok sınıflı strateji.** `LinearSVC` (liblinear) One-vs-Rest kullanır, yani 7 ikili model eğitir.
`SVC` (libsvm) ise One-vs-One kullanır: 7·6/2 = 21 ikili model eğitir ve oylama yapar.

**Zaman karmaşıklığı.** n eğitim dokümanı, nnz sıfır olmayan değer sayısı, J sınıf sayısıdır.

| | Eğitim | Tahmin (doküman başına) |
|---|---|---|
| LinearSVC (dual koordinat inişi) | Θ(J · T · nnz(X)); T: iterasyon sayısı | Θ(J · nnz(x)) |
| SVC-RBF (SMO) | ampirik olarak Θ(n²)–Θ(n³) çekirdek hesabı, her biri Θ(nnz) | Θ(n_SV · nnz(x)) |

RBF modelinin tahmin maliyeti destek vektörü sayısıyla (n_SV) doğru orantılı büyür.
Linear modelde ise tahmin yalnızca J adet iç çarpımdır.

## 3. Veri

TTC4900, 7 kategoride toplam 4900 haber içerir (`results/d0_kategori_dagilimi.csv`):

| siyaset | dunya | ekonomi | kultur | saglik | spor | teknoloji |
|---|---|---|---|---|---|---|
| 700 | 700 | 700 | 700 | 700 | 700 | 700 |

**Veri tamamen dengelidir.** Bu nedenle class_weight deneyi için yapay dengesizlik oluşturulmuştur
(Bölüm 5.6). Ortalama doküman uzunluğu 268,7 kelimedir. En uzun haberler siyaset (ort. 336,7),
sağlık (330,0) ve ekonomi (326,9) kategorilerinde, en kısalar dünya (193,0) ve spor (205,4)
kategorilerindedir (`results/d0_dokuman_uzunlugu.csv`).

Derlem dağıtıcı tarafından önceden küçük harfe çevrilmiş ve noktalaması temizlenmiştir. Kesme işaretli
ekler ayrı kelime olarak bırakılmış (`mhp nin`), çok kelimeli özel isimler ise alt çizgiyle
birleştirilmiştir (`koray_aydın`, `ak_parti`).

![Kategori dağılımı](results/d0_kategori_dagilimi.png)  
*Şekil 1. TTC4900 kategori dağılımı*

## 4. Yöntem

### 4.1 Ön işleme (`src/preprocess.py`)

1. **RegEx temizliği:** URL'ler, rakamlar ve noktalama silinir. Derlem zaten temiz olsa da demo
   ekranına yapıştırılan ham metin için bu adım gereklidir.
2. **Türkçe uyumlu küçük harf:** Python'un `str.lower()` fonksiyonu `I` harfini `i`ye çevirir,
   oysa Türkçede doğrusu `ı`dır. Önce `I→ı` ve `İ→i` dönüşümü yapılır, sonra küçültülür
   (birim testi: `IŞIK İSTANBUL → ışık istanbul`).
3. **Stop-word:** NLTK'nın 53 kelimelik Türkçe listesine haberlerde çok sık geçen 8 işlev kelimesi
   eklenmiştir (`bir, olarak, olan, ancak, sonra, kadar, göre, değil`). Tek harfli kalıntılar da atılır.
4. **Kök bulma:** Snowball Türkçe kök bulucusu (`snowballstemmer`) kullanılmıştır. Alt çizgili özel
   isim öbekleri köke indirgenmez, çünkü kök bulucu bunları bozmaktadır (`aydın → a`).

Ön işleme sonrasında sözlük 111.028 farklı kelimeden 52.679 köke iner (%52,6 küçülme).
Tüm derlemin ön işlemesi 7,7 saniye sürer.

**Kök bulucunun sınırlılığı:** Snowball Türkçe bazı kelimeleri fazla kırpmaktadır. Örnekler:
`milyon→milyo`, `başkan→başka`, `önce→ö`, `üye→ü`. Bunun sonucu olarak `başka` kökü hem
"başkan" hem "başka" kelimelerini temsil eder. Zemberek gibi morfolojik analizciler bu hatayı
azaltır, fakat Java bağımlılığı getirir.

### 4.2 Sızıntısız Pipeline (`src/pipeline.py`)

```
Ham metin → TurkishPreprocessor → TfidfVectorizer(sublinear_tf) → SelectKBest(MI | χ²) → LinearSVC | SVC(rbf)
```

- Veri, sınıf oranları korunarak %70 eğitim (3430) / %30 test (1470) olarak ayrılmıştır (`random_state=42`).
- Bütün model seçimi (Grid Search, K seçimi) **yalnızca eğitim setinde**, `StratifiedKFold(5, shuffle, seed=42)` ile yapılmıştır.
- Pipeline her katta baştan eğitilir. Böylece TF-IDF sözlüğü, IDF değerleri ve MI/χ² puanları yalnızca o katın eğitim kısmından öğrenilir.
- Test seti yalnızca son değerlendirmede (D3/D4) ve class_weight deneyinde (D6) kullanılmıştır. Hiçbir
  parametre veya model seçimi test skoruna göre yapılmamıştır.
- `sublinear_tf=True` ayarı derste anlatılan `1 + log(tf)` ağırlığına karşılık gelir.

### 4.3 Özellik seçimi (`src/feature_selection.py`)

Ders kitabındaki (IIR 13.5) 2×2 tablo tanımı sıfırdan kodlanmıştır. Terimin dokümanda varlığı (U)
ile dokümanın c sınıfında olup olmadığı (C) karşılaştırılır. N₁₁, N₁₀, N₀₁, N₀₀ sayılarından:

```
I(U;C) = Σ_{e_t,e_c ∈ {0,1}}  (N_{e_t e_c}/N) · log₂( N·N_{e_t e_c} / (N_{e_t·} N_{·e_c}) )
χ²     = N (N₁₁N₀₀ − N₁₀N₀₁)² / ((N₁₁+N₀₁)(N₁₁+N₁₀)(N₁₀+N₀₀)(N₀₁+N₀₀))
```

Çok sınıflı durumda bir terimin puanı, sınıflar arasındaki en yüksek puandır.
Kodun doğruluğu, kitaptaki 'export'/'poultry' örneğiyle (MI ≈ 0,0001105, χ² ≈ 284) birim
testinde kontrol edilmiştir. Bu tercihin sebebi şudur: scikit-learn'ün `chi2` fonksiyonu terimin
varlığını değil TF-IDF değerlerini toplar ve kitaptaki tanımla birebir aynı değildir.

### 4.4 Değerlendirme

Model seçiminde Macro-F1 kullanılmıştır. Ayrıca sınıf bazında Precision/Recall/F1 ve Micro-F1
raporlanmıştır. Her doküman tek bir sınıfa ait olduğundan **Micro-F1 değeri doğruluk (accuracy)
ile aynıdır.**

```
P = TP / (TP + FP),   R = TP / (TP + FN),   F1 = 2PR / (P + R)
Macro-F1 = (1/J) Σ F1(c)
Micro-F1 = 2·ΣTP / (2·ΣTP + ΣFP + ΣFN)      (toplamlar bütün sınıflar üzerinden)
```

Macro-F1 her sınıfa eşit ağırlık verir. Bu yüzden az örnekli sınıflardaki başarısızlığı Micro-F1'den daha
açık gösterir.

İki modelin test seti farkının anlamlılığı McNemar kesin testi ile sınanmıştır. Bu test, iki modelden
yalnızca birinin doğru bildiği dokümanları sayar. Bu sayılar b ve c ise ve iki model eşit başarılıysa
b ~ Binom(b + c, ½) olur; p değeri bu dağılımdan iki yönlü hesaplanır.

Süre `time.perf_counter` ile, bellek `tracemalloc` ile ayrı ayrı ve sırayla ölçülmüştür.
Model boyutu da pickle edilmiş boyut olarak raporlanmıştır.

### 4.5 Sistem mimarisi

Sistem iki akıştan oluşur:
- **Deney akışı** (`python main.py`): Veriyi indirir, bütün deneyleri çalıştırır ve sonuçları yazar.
- **Tahmin akışı** (`streamlit run app.py`): Kaydedilmiş modeli yükler ve kullanıcının yapıştırdığı
  metni sınıflandırır.

İki akış **aynı Pipeline nesnesini** kullanır. Bu sayede demo ekranındaki metin, eğitimdekiyle birebir
aynı ön işlemeden geçer.

```mermaid
flowchart TB
    HF[(Hugging Face<br/>TTC4900)] -->|data.py| P[data/ttc4900.parquet]
    P --> EXP[experiments.py<br/>D0–D6]
    CFG[config.py<br/>seed, C, γ, K] --> EXP
    EXP -->|build_pipeline| PIPE
    subgraph PIPE [pipeline.py: sklearn Pipeline]
        direction LR
        A[TurkishPreprocessor<br/>preprocess.py] --> B[TfidfVectorizer] --> C[SelectKBest<br/>feature_selection.py] --> D[LinearSVC / SVC-rbf]
    end
    EXP -->|evaluate.py| RES[results/<br/>CSV, PNG, ozet.json]
    EXP -->|joblib| M[results/model.joblib]
    M --> CLF[classifier.py<br/>NewsClassifier]
    CLF --> APP[app.py<br/>Streamlit demo]
    U([Kullanıcı metni]) --> APP --> L([Kategori + karar puanları])
```

**Sınıf yapısı.** Durum tutan üç bileşen sınıf olarak yazılmıştır. Durum tutmayan hesaplar (MI/χ²
puanları, metrikler, grafikler) ise saf fonksiyonlardır; bu fonksiyonlar sınıflar tarafından çağrılır.

```mermaid
classDiagram
    direction LR
    class TurkishPreprocessor {
        +fit(X, y) self
        +transform(X) list~str~
    }
    class SVMExperiment {
        +Path results_dir
        +DataFrame train_df
        +DataFrame test_df
        +dict best_params
        +dict configs
        +dict pipes
        +dict summary
        +load_and_split()
        +explore()
        +grid_search()
        +feature_selection()
        +evaluate_on_test()
        +top_features()
        +class_weight_experiment()
        +save_demo_model()
        +run() dict
    }
    class NewsClassifier {
        +Pipeline pipeline
        +str model_name
        +int n_features
        +load(path)$ NewsClassifier
        +preprocess(text)$ str
        +predict(text) tuple
    }
    class Pipeline {
        <<scikit-learn>>
    }
    TransformerMixin <|-- TurkishPreprocessor
    BaseEstimator <|-- TurkishPreprocessor
    Pipeline *-- TurkishPreprocessor : ilk adım
    SVMExperiment ..> Pipeline : build_pipeline() ile kurar, eğitir
    NewsClassifier o-- Pipeline : kayıtlı modeli sarar
```

- **`TurkishPreprocessor`** scikit-learn'ün `BaseEstimator` ve `TransformerMixin` sınıflarından türer.
  Bu sayede Pipeline'ın bir adımı olarak `fit/transform` arayüzüne uyar.
- **`SVMExperiment`** deney adımları arasında taşınan durumu tutar: veri bölmesi, en iyi parametreler,
  seçilen yapılandırmalar, eğitilmiş modeller ve özet. Her deney ayrı bir metottur (D0 `explore`,
  D1 `grid_search`, D2 `feature_selection`, D3/D4 `evaluate_on_test`, D5 `top_features`,
  D6 `class_weight_experiment`);
  `run()` metodu bunları sırayla çağırır. Sonuç klasörü kurucu parametresidir
  (`SVMExperiment(results_dir=...)`), böylece deneyler başka bir klasöre de üretilebilir.
- **`NewsClassifier`** eğitim kodundan bağımsız tahmin arayüzüdür. Demo ekranı yalnızca bu sınıfı
  kullanır. Model dosyası yoksa ya da metin ön işlemeden sonra boş kalıyorsa anlaşılır bir hata verir.

| Modül | Sorumluluk |
|---|---|
| `main.py` | Giriş noktası; `SVMExperiment().run()` çağırır. |
| `src/config.py` | Bütün sabitler: seed, dosya yolları (proje köküne göre), C/γ/K listeleri, dengesizlik oranları. |
| `src/data.py` | Veriyi indirme (hata yönetimiyle) ve yükleme; etiket doğrulaması. |
| `src/preprocess.py` | `TurkishPreprocessor` sınıfı (scikit-learn `TransformerMixin`): RegEx, I/İ uyumlu küçük harf, stop-word, kök bulma. |
| `src/feature_selection.py` | IIR 13.5'e göre MI ve χ² puan fonksiyonları (`SelectKBest` ile kullanılır). |
| `src/pipeline.py` | `build_pipeline()`: dört adımlı Pipeline'ı kernel, C, γ, seçici, K ve class_weight parametreleriyle kurar. |
| `src/evaluate.py` | Süre/bellek ölçümü, F1 metrikleri, McNemar testi, Top-15 çıkarımı, bütün grafikler. |
| `src/experiments.py` | `SVMExperiment` sınıfı: D0–D6 deneyleri ve sonuçların `results/` klasörüne yazılması. |
| `src/classifier.py` | `NewsClassifier` sınıfı: kayıtlı modeli yükleme, tahmin ve sınıf karar puanları. |
| `app.py` | Streamlit demo ekranı; `NewsClassifier` kullanır, hataları kullanıcıya uyarı olarak gösterir. |
| `tests/` | 15 birim testi: I/İ dönüşümü, RegEx temizliği, MI/χ² (kitap örneği), McNemar, Pipeline (özellik seçimi, sızıntı), etiket doğrulaması, `NewsClassifier`. |

**Tasarım kararları:**
- Ön işleme Pipeline'ın içindedir. Hem test verisinin eğitime sızması önlenir hem de kaydedilen model
  ham metni doğrudan kabul eder.
- Ön işleme veriden bir şey öğrenmez. Bu yüzden doküman başına sonuçlar önbelleğe alınır
  (`lru_cache`); Grid Search'te aynı metin tekrar tekrar işlenmez ve sonuç değişmez.
- Bütün rastgelelik tek bir seed'e (`config.SEED = 42`) bağlıdır. Deneyler aynı sonuçlarla yeniden
  üretilebilir (Bölüm 8).

## 5. Deneyler ve bulgular

### 5.1 Grid Search (D1, yalnızca eğitim seti, 5-Fold, tüm sözlük)

**Linear SVM** (`results/d1_grid_linear.csv`):

| C | 0,01 | 0,1 | **1** | 10 | 100 |
|---|---|---|---|---|---|
| CV Macro-F1 | 0,8819 | 0,8994 | **0,9091** | 0,9050 | 0,9010 |

![Linear Grid Search](results/d1_grid_linear.png)  
*Şekil 2. Linear SVM Grid Search sonuçları*

Linear SVM'de C = 1'den sonra başarım hafifçe düşmektedir. Bu, marjinin fazla daralmasıyla oluşan
aşırı öğrenmeye işaret eder.

**RBF SVM** (`results/d1_grid_rbf.csv`): En iyi kombinasyon **C = 100, γ = 0,01** ile CV Macro-F1 = 0,9052 (±0,0072).
Bütün kombinasyonların CV Macro-F1 değerleri:

| C \ γ | 0,001 | 0,01 | 0,1 | 1 |
|---|---|---|---|---|
| 0,01 | 0,8311 | 0,8311 | 0,8313 | 0,8209 |
| 0,1 | 0,8311 | 0,8311 | 0,8313 | 0,8209 |
| 1 | 0,8311 | 0,8311 | 0,8856 | 0,9010 |
| 10 | 0,8311 | 0,8893 | 0,9044 | 0,9025 |
| 100 | 0,8889 | **0,9052** | 0,9041 | 0,9031 |

![RBF ısı haritası](results/d1_grid_rbf.png)  
*Şekil 3. RBF SVM Grid Search ısı haritası*

**Yorum:**
- Isı haritasında iyi sonuçlar bir köşegen boyunca dizilmiştir: (C=100, γ=0,01), (C=10, γ=0,1) ve (C=1, γ=1).
  Bölüm 2'deki yaklaşıma göre ilk iki noktanın etkin cezası `C_eff ≈ 2γe^{−2γ}C` yaklaşık 1,96 ve
  1,64'tür. Bu değerler Linear SVM'in en iyi C değeriyle (1) aynı mertebededir. Bu, RBF SVM'in
  en iyi bölgesinde neredeyse doğrusal bir sınıflandırıcı gibi çalıştığını düşündürmektedir.
- `C·γ` değerinin çok küçük olduğu sol üstteki 9 hücre yaklaşık 0,831 vermiştir. Dikkat çekici olan
  şudur: γ sabitken C değiştirilse bile skor **birebir aynı** kalmaktadır (örneğin γ=0,001 için C=0,01,
  0,1, 1 ve 10'da 0,83107). Olası açıklama: çok güçlü düzenlileştirmede tüm αᵢ değerleri C sınırına
  dayanır. Bu durumda karar fonksiyonu `C·Σyᵢ K(xᵢ,x) + b` olur ve sınıf sıralaması C'den bağımsızdır.
  Model, sınıf merkezlerine benzeyen (Rocchio'ya yakın) bir sınıflandırıcıya dönüşür.
- Grid Search tablolarındaki `mean_fit_time` sütunu 8 çekirdekte paralel çalışma sırasında ölçüldüğü
  için gürültülüdür. Süre karşılaştırması için Bölüm 5.4'teki sıralı ölçümler kullanılmalıdır.

### 5.2 Özellik seçimi: MI ve χ² ile K (D2, 5-Fold CV)

En iyi C ve γ sabit tutularak ölçülmüştür. Değerler CV Macro-F1'dir (`results/d2_ozellik_secimi.csv`):

| Model + seçici | K=100 | 500 | 1000 | 5000 | Tüm sözlük (≈44,9 bin) |
|---|---|---|---|---|---|
| Linear + χ² | 0,7839 | 0,8711 | 0,8948 | 0,9036 | **0,9091** |
| Linear + MI | 0,7838 | 0,8765 | 0,8909 | 0,9038 | **0,9091** |
| RBF + χ² | 0,7144 | 0,8544 | 0,8809 | 0,8975 | **0,9052** |
| RBF + MI | 0,7308 | 0,8624 | 0,8850 | 0,9001 | **0,9052** |

![F1 - K grafiği](results/d2_ozellik_secimi.png)  
*Şekil 4. Özellik sayısı K'ye göre Macro-F1 ve Micro-F1*

**Yorum:**
- Başarım K ile düzenli olarak artmış, en iyi sonuç her iki model için de tüm sözlükle alınmıştır.
  SVM, düzenlileştirme sayesinde gereksiz özelliklerden pek zarar görmez.
- K = 5000 (özelliklerin yaklaşık %11'i) kullanıldığında kayıp yalnızca 0,005–0,008'dir.
  Hızın ve model boyutunun önemli olduğu durumlarda bu iyi bir ödünleşimdir.
- Küçük K değerlerinde RBF daha fazla zarar görmüştür (K=100'de 0,71–0,73, Linear'da 0,78).
  MI bu bölgede RBF için χ²'den biraz daha iyidir.
- Diğer farklar kat standart sapmalarıyla (yaklaşık 0,007–0,018) aynı büyüklüktedir.
  Bu yüzden MI ile χ² arasında genel bir üstünlük iddia edilemez.

### 5.3 Test seti sonuçları (D3)

Seçilen yapılandırmalar (CV'ye göre): Linear için C=1 ve tüm sözlük; RBF için C=100, γ=0,01 ve tüm sözlük.
Sınıf bazında sonuçlar `results/d3_test_rapor_linear.csv` ve `results/d3_test_rapor_rbf.csv`
dosyalarındadır. Bütün deneylerin özeti `results/ozet.json` dosyasındadır.

| Sınıf | Linear P | Linear R | Linear F1 | RBF P | RBF R | RBF F1 |
|---|---|---|---|---|---|---|
| siyaset | 0,9082 | 0,8952 | 0,9017 | 0,9020 | 0,8762 | 0,8889 |
| dunya | 0,8905 | 0,8905 | 0,8905 | 0,8744 | 0,8952 | 0,8847 |
| ekonomi | 0,8693 | 0,8238 | 0,8460 | 0,8660 | 0,8619 | 0,8640 |
| kultur | 0,9309 | 0,9619 | 0,9461 | 0,9259 | 0,9524 | 0,9390 |
| saglik | 0,9361 | 0,9762 | 0,9557 | 0,9619 | 0,9619 | 0,9619 |
| spor | 0,9855 | 0,9714 | 0,9784 | 0,9902 | 0,9667 | 0,9783 |
| teknoloji | 0,9052 | 0,9095 | 0,9074 | 0,9005 | 0,9048 | 0,9026 |
| **Macro-F1** | | | **0,9180** | | | **0,9171** |
| **Micro-F1 (= doğruluk)** | | | **0,9184** | | | **0,9170** |

McNemar testi (`results/d3_mcnemar_linear_rbf.csv`): 1470 test dokümanından 15 tanesini yalnızca
Linear SVM, 13 tanesini yalnızca RBF SVM doğru sınıflandırmıştır. Kesin binom testine göre
**p = 0,85** çıkmıştır; fark istatistiksel olarak anlamlı değildir (α = 0,05).

Toplamda Linear 1350, RBF 1348 dokümanı doğru bilmiştir; fark yalnızca 2 dokümandır. Test
başarımları **pratikte aynıdır**. En zor sınıf iki model için de ekonomidir; en kolay sınıf spordur.

| Linear | RBF |
|---|---|
| ![](results/d3_karisiklik_linear.png) | ![](results/d3_karisiklik_rbf.png) |

*Şekil 5. Test setinde karışıklık matrisleri*

**Hata analizi.** Karışıklık matrislerinde satırlar gerçek, sütunlar tahmin edilen sınıftır:
- Linear SVM ekonomi haberlerinin 37'sini yanlış sınıflandırmıştır. Bunların 11'i dünya, 10'u teknoloji,
  8'i siyaset olarak etiketlenmiştir. RBF'de de sıralama aynıdır (10, 9, 8).
- Karışıklık iki yönlüdür: teknoloji haberlerinin en sık karıştığı sınıf ekonomidir (Linear 9, RBF 11),
  siyaset haberlerininki ise dünyadır (Linear 9, RBF 11).
- Olası neden konuların gerçekten örtüşmesidir. Örneğin bir teknoloji şirketinin satış haberi hem
  ekonomi hem teknoloji terimleri içerir. Spor haberlerinin kendine özgü sözlüğü ise bu sınıfı en kolay
  sınıf yapmaktadır.

### 5.4 Süre ve bellek (D4)

Ölçümler tam eğitim seti (3430 doküman) ve test seti (1470 doküman) üzerinde sırayla yapılmıştır
(`results/d4_test_ve_verimlilik.csv`):

| | Linear SVM | RBF SVM | Oran |
|---|---|---|---|
| Eğitim süresi | 2,11 s | 15,52 s | RBF 7,3× yavaş |
| Test süresi (1470 dok.) | 0,35 s | 4,19 s | RBF 12,1× yavaş |
| Doküman başına tahmin | 0,23 ms | 2,85 ms | |
| Model boyutu (Pipeline, pickle) | 3,37 MB | 5,10 MB | |
| Yalnızca SVM bileşeni | 2,40 MB | 4,12 MB | |
| Destek vektörü sayısı | (yok) | 2570 / 3430 (%74,9) | |
| Tepe bellek (tracemalloc) | 20,95 MB | 20,95 MB | |

**Yorum:**
- RBF modeli eğitim dokümanlarının yaklaşık dörtte üçünü destek vektörü olarak saklamaktadır.
  Tahmin maliyeti Θ(n_SV · nnz) olduğundan test süresi 12 kat artmıştır. Bu sonuç Bölüm 2'deki
  karmaşıklık analiziyle uyumludur.
- Linear model yalnızca 7 × 44.861 boyutlu bir ağırlık matrisi saklar (float64 ile ≈ 2,4 MB).
  Bu da ölçülen SVM boyutuyla örtüşmektedir.
- **Ölçüm sınırlılığı:** `tracemalloc` yalnızca Python/NumPy tarafındaki bellek ayırmalarını görür.
  İki modelde aynı çıkan tepe değer TF-IDF adımına aittir. liblinear/libsvm'in C tarafında ayırdığı
  bellek bu sayıya dahil değildir. Bu yüzden modeller arasındaki bellek farkı için model boyutu daha
  güvenilir bir göstergedir.
- Süreler, önbelleği ısınmış ön işleme ile ölçülmüştür; ön işleme ayrıca 4900 doküman için 7,7 s
  sürmektedir.
- Süreler makineye ve ana göre değişir. Aynı makinedeki ilk çalıştırmada oranlar 10,4× (eğitim) ve
  14,5× (test) çıkmıştı. Kesin oran değişse de RBF'nin bir büyüklük mertebesi yavaş olduğu sonucu
  iki ölçümde de aynıdır.

![Süreler](results/d4_sure.png)  
*Şekil 6. Eğitim ve test süreleri*

### 5.5 Linear SVM ağırlıkları: sınıf başına Top-15 terim (D5)

![Top-15](results/d5_top15.png)  
*Şekil 7. Linear SVM'de sınıf başına en yüksek ağırlıklı 15 terim*

Her sınıf için w katsayısı en pozitif olan 15 terim (kök), büyükten küçüğe sıralı
(katsayılar: `results/d5_top15.csv`):

| Sınıf | En ayırt edici 15 terim |
|---|---|
| siyaset | `chp`, `ak_parti`, `kılıçdaroğlu`, `başbakan_erdoğan`, `milletvekil`, `erdoğa`, `başbakan_recep_tayyip_erdoğan`, `mhp`, `bdp`, `tbmm`, `anka`, `meclis`, `arınç`, `chp_genel_başkanı_kemal_kılıçdaroğlu`, `terör` |
| dunya | `ciha`, `aa`, `asker`, `israil`, `eyalet`, `bm`, `nın`, `bildiril`, `mısır`, `lider`, `bölge`, `suri`, `başkent`, `devlet_başkanı`, `dışiş` |
| ekonomi | `yüz`, `kredi`, `banka`, `yönetim_kurulu`, `vergi`, `euro`, `lira`, `fiyat`, `yatır`, `milyar`, `enerji`, `sektör`, `marka`, `ticar`, `üret` |
| kultur | `film`, `eser`, `kitap`, `sanat`, `müzik`, `yazar`, `konser`, `sahne`, `festival`, `sinema`, `sanatçı`, `sergi`, `yönetme`, `filmi`, `tiyatro` |
| saglik | `hastalık`, `hasta`, `sağlık`, `dr`, `ilaç`, `kanser`, `araştırma`, `ameliyat`, `tedav`, `bebek`, `uzma`, `sağlık_bakanlığı`, `cerrah`, `hekim`, `reçe` |
| spor | `maç`, `kulüp`, `tak`, `yarış`, `spor`, `futbolcu`, `taraftar`, `federasyo`, `sporcu`, `şampiyo`, `transfer`, `antrenör`, `saray`, `turnuva`, `karşılaşma` |
| teknoloji | `internet`, `google`, `kullanıç`, `bilgisayar`, `kullanıcı`, `facebook`, `apple`, `nas`, `ipho`, `microsoft`, `oy`, `telefo`, `teknoloj`, `uzay`, `adam` |

Terimlerin çoğu konuyla doğrudan ilgilidir.

Dikkat çeken bulgular:
- **Kaynak izi:** "dünya" sınıfının en güçlü iki terimi `ciha` ve `aa`'dır. Bunlar büyük olasılıkla
  Cihan Haber Ajansı ve Anadolu Ajansı adlarıdır. Bu durumda model kısmen konuyu değil, haberin
  kaynağını öğrenmektedir. Bu, derlemin bir yanlılığıdır ve başka kaynaklardan gelen haberlerde
  başarımı düşürebilir.
- **Ek kalıntısı:** `nın` gibi, kesme işaretinden ayrılmış ekler de ayırt edici çıkmıştır.
- **Aşırı kırpma:** `kullanıç`, `telefo`, `ipho`, `erdoğa`, `tak` (takım) gibi kökler Bölüm 4.1'deki
  Snowball sınırlılığını göstermektedir.
- **Özel isim öbekleri** (`başbakan_erdoğan`, `yönetim_kurulu`, `sağlık_bakanlığı`) korunduğu için
  güçlü özellikler olarak listeye girmiştir.

### 5.6 class_weight deneyi (D6) — yapay dengesizlik

> **Önemli:** TTC4900 dengeli olduğu için dengesizlik **yapay olarak ve yalnızca eğitim setinde**
> oluşturulmuştur. Eğitim setindeki bazı sınıflardan seed'li rastgele örnekleme ile doküman atılmıştır.
> Test seti (her sınıftan 210 doküman) hiç değiştirilmemiştir. C ve γ değerleri dengeli veride bulunan
> en iyi değerlerdir.

Dengesiz eğitim seti (`results/d6_dengesiz_egitim_dagilimi.csv`, toplam 1862 doküman, oran 10:1):

| siyaset | dunya | ekonomi | kultur | saglik | spor | teknoloji |
|---|---|---|---|---|---|---|
| 490 (%100) | 490 (%100) | 490 (%100) | 147 (%30) | 147 (%30) | 49 (%10) | 49 (%10) |

Sonuçlar test setinde ölçülmüştür (`results/d6_class_weight.csv`):

| Model | class_weight | Macro-F1 | Micro-F1 | Recall spor | Recall teknoloji |
|---|---|---|---|---|---|
| Linear | None | 0,8255 | 0,8299 | 0,7524 | 0,4667 |
| Linear | balanced | **0,8507** | **0,8531** | **0,8095** | **0,5571** |
| RBF | None | 0,8055 | 0,8102 | 0,7048 | 0,4333 |
| RBF | balanced | 0,8107 | 0,8150 | 0,7095 | 0,4524 |

![class_weight](results/d6_class_weight.png)  
*Şekil 8. Dengesiz eğitim setinde class_weight etkisi*

**Yorum:**
- `balanced` ayarı her sınıfın C cezasını `n / (J · n_c)` katsayısıyla çarpar, yani az örnekli
  sınıfların hatalarını daha ağır cezalandırır.
- Linear SVM'de Macro-F1 +0,025 artmıştır. En büyük kazanç en az örnekli iki sınıfın recall
  değerindedir: teknoloji +0,09, spor +0,06.
- McNemar testine göre (`results/d6_mcnemar_class_weight.csv`) Linear SVM'de 40 dokümanı yalnızca
  `balanced`, 6 dokümanı yalnızca `None` modeli doğru bilmiştir; fark anlamlıdır (p ≈ 3·10⁻⁷). RBF'de bu
  sayılar 10 ve 3'tür; fark anlamlı değildir (p = 0,09).
- RBF SVM'de kazanç küçüktür (+0,005). Olası bir açıklama, RBF için seçilen C=100 değerinin zaten
  çok yüksek olmasıdır: hatalar ağır cezalandırıldığı için sınıf ağırlıklarının göreli etkisi azalır.
- Dengesizlik iki model için de başarımı düşürmüştür (dengeli veride yaklaşık 0,918'e karşı 0,81–0,85).
  `balanced` ayarı bu kaybın yalnızca bir kısmını telafi eder. Doküman atıldığı için eğitim seti de
  3430'dan 1862'ye inmiştir; düşüşün ne kadarının dengesizlikten, ne kadarının veri azalmasından
  kaynaklandığı bu deneyle ayrılamaz. `None` ile `balanced` karşılaştırması bundan etkilenmez, çünkü
  ikisi de aynı eğitim setini kullanır.
- Bu deney tek bir bölme ve tek bir seed ile yapılmıştır, yani varyans tahmini yoktur.

### 5.7 Demo ekranı

`streamlit run app.py` ile açılan ekrana bir haber metni yapıştırılır. Ekran, tahmin edilen kategoriyi ve
bütün sınıfların karar puanlarını grafik olarak gösterir. İstenirse modelin gördüğü ön işlenmiş metin de
açılabilir. Metin boşsa ya da model henüz eğitilmemişse kullanıcıya ne yapması gerektiği yazılır.

![Demo ekranı](docs/demo_ekrani.png)  
*Şekil 9. Demo ekranı: örnek bir haberin sınıflandırılması*

Karar puanı, metnin ilgili sınıfın hiperdüzlemine göre konumudur (`wᵀx + b`); olasılık değildir. Pozitif
puan metnin o sınıfa ait tarafta kaldığını gösterir ve en yüksek puanlı sınıf seçilir.

## 6. Tartışma ve model seçimi

- **Başarım:** CV'de (0,9091'e karşı 0,9052) ve test setinde (0,9180'e karşı 0,9171) Linear SVM
  RBF'ye eşit ya da çok az üstündür. Fark istatistiksel olarak anlamlı değildir (McNemar p = 0,85).
- **Neden RBF kazanmıyor?** Yaklaşık 45 bin boyutlu seyrek TF-IDF uzayında, sınıfların doğrusal bir
  hiperdüzlemle ayrılabilmesi için zaten yeterli boyut vardır (Joachims, 1998). RBF'nin doğrusal
  olmayan esnekliği ek bilgi getirmemektedir. Bölüm 5.1'deki köşegen yapı da RBF'nin en iyi
  bölgesinde doğrusala yakın davrandığını düşündürmektedir.
- **Maliyet:** Linear SVM yaklaşık 7–10 kat hızlı eğitilir, 12–15 kat hızlı tahmin yapar ve daha küçüktür.
  Ayrıca w katsayıları yorumlanabilir (Bölüm 5.5); RBF modelinde böyle doğrudan bir yorum yoktur.
- **Dengesiz veri:** `class_weight='balanced'` Linear SVM'de anlamlı bir iyileşme sağlamıştır
  (p ≈ 3·10⁻⁷). RBF'deki küçük artış istatistiksel olarak anlamlı değildir (p = 0,09).
- **Sonuç:** Bu görev için **Linear SVM** önerilir. Demo ekranı da CV skoruna göre seçilen Linear
  SVM modelini kullanmaktadır.

## 7. Sınırlılıklar

- Tek bir veri seti ve tek bir eğitim/test bölmesi kullanılmıştır. CV standart sapmaları raporlanmış
  olsa da test sonuçları tek bölmeye aittir.
- Snowball kök bulucusu aşırı kırpma yapmaktadır (Bölüm 4.1).
- Derlemde haber ajansı adı gibi kaynak izleri vardır (Bölüm 5.5).
- Bellek ölçümü C kütüphanelerinin ayırdığı belleği kapsamamaktadır (Bölüm 5.4).
- Süreler tek bir makinede ölçülmüştür.

## 8. Tekrarlanabilirlik

- Bütün rastgelelik `SEED = 42` (`src/config.py`) ile sabittir: bölme, CV katları, LinearSVC ve
  dengesizlik örneklemesi. Aynı kod, temiz bir klonda yeniden çalıştırıldığında tüm F1 değerleri
  aynen elde edilmiştir; yalnızca süre ölçümleri değişir. Python 3.12.10 ile yapılan temiz kurulumda da
  F1 değerleri aynıdır (süre oranları: eğitim 9,9×, test 11,6×).
- Komutlar: `python main.py` (tüm deneyler, bu makinede yaklaşık 10 dakika), `python -m pytest`,
  `streamlit run app.py`.
- Ortam: Windows 11, AMD64 işlemci (8 mantıksal çekirdek), Python 3.15.2, scikit-learn 1.10.0,
  NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, pyarrow 26.0.1, matplotlib 3.11.2,
  snowballstemmer 3.2.1, Streamlit 1.68.0.

## Kaynaklar

- Manning, C. D., Raghavan, P., Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. Bölüm 13 (özellik seçimi), Bölüm 15 (SVM).
- Joachims, T. (1998). Text categorization with Support Vector Machines: Learning with many relevant features. *ECML*.
- Yıldırım, S., Yıldız, T. (2018). A comparative analysis of text classification for Turkish language. *Pamukkale Univ. Mühendislik Bilimleri Dergisi*, 24(5), 879–886. doi:10.5505/pajes.2018.15931 (TTC4900 veri seti).
- Pedregosa, F. vd. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12.
