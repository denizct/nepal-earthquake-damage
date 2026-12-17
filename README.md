# 🏗️ Deprem Yapı Hasar Derecesi Tahmini ve Web Tabanlı Tahminleme Uygulaması

**Dokuz Eylül Üniversitesi — Yönetim Bilişim Sistemleri (YBS 4015 Yapay Zeka)**  
**Eğitmen:** Doç. Dr. Kutan Koruyan  
**Ekip:** Deniz Can Tokpunar (`2022469171`) • Teo Can Kocagül (`2023469101`) • Yağmur Güloğlu (`2023469161`)

🌐 **Canlı Uygulama (Streamlit Cloud):** [Uygulamayı Aç](https://deprem-hasar-tahmini.streamlit.app)

---

## 🎯 Proje Özeti

Bu proje, **2015 Nepal Gorkha Depremi (Mw 7.8)** sonrasında toplanan **260.601 bina kaydı** ve **38 orijinal yapısal/coğrafi özellik** (DrivenData — *Richter's Predictor*) kullanılarak binaların deprem hasar derecesini (**Düşük / Orta / Ağır**) tahmin eden, açıklanabilir (SHAP) ve web tabanlı canlı bir makine öğrenmesi sistemi geliştirir.

| Metrik / Özellik | Değer |
| :--- | :--- |
| **Toplam Veri** | `260.601` bina (%80 Eğitim: `208.480` • %20 Kilitli Test: `52.121`) |
| **Özellik Sayısı** | `38` orijinal sütun (yeni özellik türetmeden, sıfır veri sızıntısı) |
| **Final Model** | `XGBoost (Optuna Tuned — 25 Deneme)` (`9.79 MB`) |
| **Nihai %20 Test Skoru** | **F1-Micro: `0.7519`** • **F1-Macro: `0.7033`** (Eşik `%40` ile `0.7051`) |
| **DrivenData Benchmark** | `2.872` katılımcı içinde **#320–#324 (İlk %11)** — Liderle fark yalnızca `0.0046` |

---

## 📊 Keşifsel Veri Analizi (EDA)

Veri setinde eksik değer bulunmamakla birlikte belirgin sınıf dengesizliği (`%9.6` Düşük, `%56.9` Orta, `%33.5` Ağır), `age == 995` kodlu yaş anomalisi (`1.390` bina) ve yüksek kardinaliteli konum kodları (`31` bölge, `1.414` ilçe, `11.380` mahalle) tespit edilmiştir.

![Hedef Sınıf Dağılımı](artifacts/figures/01_hedef_dagilimi.png)

* **Malzeme ve Konum Etkisi:** Çamur harçlı taş (`mud_mortar_stone`) ve kerpiç yapılarda ağır hasar oranı çok yüksekken, mühendislikli betonarme ve çimento harçlı tuğla yapılarda yıkım oranı sert biçimde düşmektedir.
* **Doğrusal İlişkiler:** Sayısal değişkenler ile hasar sınıfı arasındaki tekil Pearson korelasyonları düşük olduğundan doğrusal olmayan ağaç toplulukları kritik avantaj sağlamıştır.

![Malzeme ve Hasar İlişkisi](artifacts/figures/03_malzeme_hasar.png)
![Coğrafi Risk Dağılımı](artifacts/figures/04_bolge_hasar.png)
![Korelasyon Matrisi](artifacts/figures/05_korelasyon_matrisi.png)

---

## ⚙️ Sızıntısız Ön İşleme ve Modelleme Hattı

Veri sızıntısını (data leakage) önlemek için tüm dönüşümler tek bir `scikit-learn Pipeline` içine alınmış ve her çapraz doğrulama katında yalnızca eğitim verisiyle fit edilmiştir:

1. **Kilitli Hold-Out Ayrımı:** Verinin `%20`'si en başta tabakalı (stratified) olarak ayrılıp final değerlendirmeye kadar kilitli tutulmuştur.
2. **Anomali Temizliği:** `age == 995` değerleri `NaN` yapılıp eğitim katının kendi medyanı ile doldurulmuştur.
3. **Kodlama ve Ölçekleme:** 5 sayısal sütun `StandardScaler`, 8 kategorik sütun `OneHotEncoder`, 22 binary sütun `passthrough`, yüksek kardinaliteli `geo_level_1/2/3` kodları ise iç çapraz doğrulamalı **`TargetEncoder`** ile işlenmiştir.

### 5-Fold Stratified CV Model Karşılaştırması

| Model | CV F1-Micro (Acc) | CV F1-Macro |
| :--- | :---: | :---: |
| **XGBoost (Optuna Tuned)** ⭐ | **0.7462** | **0.6951** |
| XGBoost (Varsayılan) | 0.7463 | 0.6949 |
| LightGBM | 0.7461 | 0.6949 |
| Random Forest | 0.7446 | 0.6876 |
| CatBoost | 0.7445 | 0.6903 |
| Logistic Regression | 0.7339 | 0.6690 |
| Decision Tree (`max_depth=15`) | 0.7183 | 0.6572 |
| Logistic Regression (Balanced) | 0.6904 | 0.6627 |

---

## 🧪 Nihai %20 Test, SHAP ve Afet Yönetimi Eşik Analizi

En yüksek `F1-Macro` skorunu veren **XGBoost (Optuna Tuned)** modeli `%80` eğitim verisinin tamamıyla eğitilip `%20` Test setinde (`52.121` bina) sınanmıştır. Gerçekte Ağır Hasarlı `17.444` binanın yalnızca **`102`'si (`%0.58`)** Düşük Hasar tahmin edilmiştir.

![Nihai Test Karmaşıklık Matrisi](artifacts/figures/06_confusion_matrix.png)

### SHAP Açıklanabilirlik Analizi

![SHAP Global Özellik Önemi](artifacts/figures/07_shap_global_importance.png)
![SHAP Ağır Hasar Beeswarm](artifacts/figures/08_shap_agir_hasar_beeswarm.png)

### Tek Model, 3 Saha Senaryosu (Threshold Tuning)

Model yeniden eğitilmeden yalnızca Ağır Hasar karar eşiği ayarlanarak genel doğruluk ile can güvenliği (Ağır Hasar Recall) arasındaki denge yönetilmiştir:

| Saha Senaryosu | F1-Micro | F1-Macro | Ağır Recall | Ağır Precision | Kaçan Ağır→Orta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standart Mod (Argmax)** | **0.7519** | 0.7033 | %64.33 | **%76.80** | 6.121 |
| **Dengeli Risk Modu (Eşik ≥ %40)** | 0.7477 | **0.7051** | %72.14 | %71.58 | 4.758 (-1.363) |
| **Yüksek Güvenlik Modu (Eşik ≥ %35)** | 0.7412 | 0.7022 | **%76.19** | %68.64 | 4.052 (-2.069) |

![Eşik Analizi Karmaşıklık Matrisleri](artifacts/figures/09_threshold_tuning_cm.png)

---

## 💻 Web Uygulaması Özellikleri (`app.py`)

* **Projeksiyon Dostu Dark Tema & Sunum Kumandası:** Slayt yerine tarayıcı üzerinden yukarıdan aşağıya 7 bölümlük akış ve kaydırdıkça aktif bölümü takip eden (ScrollSpy) sol menü.
* **Risk Etiketli Hiyerarşik Bölge Seçimi:** Sadece eğitim verisinden türetilmiş gerçek il/ilçe/mahalle kombinasyonları ve risk yüzdeleri.
* **Gerçek Test Binası Kıyaslama:** Modelin eğitimde hiç görmediği `%20` Test setinden tek tıkla bina yükleyip 2015 depremi gerçek sonucuyla anlık karşılaştırma.
* **Canlı Eşik Seçici ve What-If Güçlendirme Simülatörü:** Aynı konumdaki binanın yapısal malzemeleri modern standartlara yükseltildiğinde ağır hasar olasılığındaki düşüşü canlı hesaplama.

---

## 🚀 Yerelde Çalıştırma

```bash
git clone [https://github.com/denizct/nepal-earthquake-damage.git](https://github.com/denizct/nepal-earthquake-damage.git)
cd nepal-earthquake-damage
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Proje Yapısı

```text
nepal-earthquake-damage/
├── .streamlit/config.toml            # Dark tema yapılandırması
├── artifacts/
│   ├── best_model.joblib             # Final sıkıştırılmış XGBoost pipeline (9.79 MB)
│   ├── app_reference_data.json       # Hiyerarşik bölge profilleri & 30 test örneği
│   ├── best_xgb_params.json          # Optuna en iyi hiperparametreler
│   ├── model_comparison.csv          # 8 modelin 5-Fold CV sonuçları
│   └── figures/                      # EDA, Confusion Matrix, SHAP ve Eşik grafikleri (01-09)
├── notebooks/
│   ├── 01_eda_ve_temizlik.ipynb      # Keşifsel veri analizi ve görselleştirme
│   └── 02_modelleme_ve_shap.ipynb    # Pipeline, CV, Optuna, Test, SHAP ve Eşik analizi
├── app.py                            # Tek sayfa sunum ve canlı tahmin Streamlit uygulaması
└── requirements.txt                  # Python bağımlılıkları
```
