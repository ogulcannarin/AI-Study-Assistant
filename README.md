# 🧠 DeepLearnAI – Derin Öğrenme Tabanlı Akıllı Öğrenme Asistanı

![Deep Learning](https://img.shields.io/badge/Derin_%C3%96%C4%9Frenme-TensorFlow-orange?style=flat-square&logo=tensorflow)
![Python](https://img.shields.io/badge/Dil-Python-blue?style=flat-square&logo=python)
![Keras](https://img.shields.io/badge/Kütüphane-Keras-red?style=flat-square&logo=keras)

DeepLearnAI, öğrencilerin çalışma alışkanlıkları ve çeşitli çevresel faktörlere dayanarak akademik performanslarını (sınav puanlarını) tahmin etmeyi amaçlayan akıllı bir derin öğrenme (Deep Learning) asistanıdır. Yapay sinir ağları kullanılarak geliştirilen bu model, regresyon problemi çözerek isabetli puan tahminleri üretir.

---

## 📋 Projenin Amacı

Bu proje, bir öğrencinin günlük rutinleri, çalışma saati, uyku düzeni ve stres seviyesi gibi bileşenlerin sınav başarısı üzerindeki etkisini modelleyerek öğrencilere geri bildirim sunmayı hedeflemektedir. Veri seti proje içerisinde sentetik olarak oluşturulmuş ve ardından bu veri kullanılarak bir Dense Neural Network (Tam Bağlı Sinir Ağı) inşa edilmiştir.

---

## 📊 Veri Seti Özellikleri (Features)

Modelin eğitimi için üretilen veri seti toplam **5000** örnekten (öğrenci) oluşmaktadır. Model, modeli besleyen girdi özelliklerinden yola çıkarak `score` değerini tahmin eder.

| Özellik Adı | Açıklama |
| :--- | :--- |
| `study_hours` | Günlük ders çalışma süresi (saat). |
| `sleep_hours` | Günlük ortalama uyku süresi (saat). |
| `phone_usage` | Günlük telefon kullanım süresi (saat). |
| `attendance` | Derslere katılım oranı (%). |
| `stress_level` | Öğrencinin stres seviyesi (1-10 arası). |
| `correct_rate` | Deneme veya ödevlerdeki doğru cevaplama oranı (%). |
| `previous_score` | Bir önceki sınavdan alınan puan. |
| **`score` (Hedef Değişken)** | **Öğrencinin alması beklenen tahmin edilen sınav puanı.** |

> 📌 Veri seti rastgele (random) oluşturulmuş olup her bir ağırlığın nihai puan üzerindeki etkisi matematiksel olarak belirli oranlarla dağıtılmış ve gerçek dünyayı yansıtabilmesi için **normal dağılıma sahip gürültü (noise)** eklenmiştir.

---

## ⚙️ Yapay Sinir Ağı Mimarisi

Öğrenci notunu tahmin etmek üzere Keras kütüphanesi ile bir **Sequential (Sıralı)** model oluşturulmuştur. Modelde aşırı öğrenmeyi (overfitting) engellemek amacıyla çeşitli teknikler uygulanmıştır.

* **Girdi Katmanı (Input):** Özellik matrisini kabul eder (`X_train.shape[1]`). Veriler modele verilmeden önce `StandardScaler` ile ölçeklendirilmiştir.
* **Gizli Katman - 1:** 64 Nöron `ReLU` aktivasyon fonksiyonu.
* **Gizli Katman - 2:** 128 Nöron `ReLU` aktivasyon fonksiyonu.
* **Dropout:** %30 (`0.3`) oranında Dropout ile aşırı öğrenmenin engellenmesi.
* **Gizli Katman - 3:** 64 Nöron `ReLU` aktivasyon fonksiyonu.
* **Çıktı Katmanı (Output):** 1 Nöron (Regresyon görevi olduğu için lineer çıktı üretilir).

### 🛠 Model Eğitim Konfigürasyonları
- **Optimizasyon Algoritması (Optimizer):** `Adam`
- **Kayıp Fonksiyonu (Loss):** `Mean Squared Error (MSE)`
- **Değerlendirme Metriği (Metrics):** `Mean Absolute Error (MAE)`
- **Erken Durdurma (Early Stopping):** Aşırı öğrenmeyi önlemek için `patience=10` parametresi ile kullanılmış ve en iyi ağırlıklar modele geri yüklenmiştir (`restore_best_weights=True`).
- **Validasyon Bölünmesi (Validation Split):** %20

---

## 🚀 Kurulum ve Çalıştırma

Model, Jupyter Notebook (`ogrenci_tahmn.ipynb`) ortamında geliştirilmiştir. Bilgisayarınızda çalıştırmak için aşağıdaki adımları takip edebilirsiniz.

1. **Gerekli Kütüphanelerin Yüklenmesi:**
   Terminal veya komut satırınızda aşağıdaki komutu çalıştırarak gerekli bağımlılıkları indirin:
   ```bash
   pip install numpy pandas matplotlib scikit-learn tensorflow
   ```

2. **Notebook'u Başlatma:**
   Jupyter Notebook'u açın ve ilgili dosyayı çalıştırın:
   ```bash
   jupyter notebook ogrenci_tahmn.ipynb
   ```

3. Gerekli kütüphaneleri notebook içerisine içe aktardıktan sonra hücreleri sırasıyla çalıştırarak:
   - Sentetik veri setini üretebilir (`student_dataset.csv`),
   - Verileri analiz edebilir (Korelasyon ısı haritaları ve histogram grafikleri),
   - Modeli eğitebilir ve **Loss / Validation Loss** grafikleri ile sonuçları inceleyebilirsiniz.

---

## 📈 Veri Analizi ve Sonuçlar
Notebook içerisinde verilerin dağılımları histogram grafikleri ile çizdirilmiş, faktörlerin (birlikte) birbiri ile olan ilişkisini görmek amacıyla bir **Korelasyon Matrisi** hazırlanmıştır. Modelin eğitimi tamamlandıktan sonra ise, Eğitim ve Doğrulama seti üzerindeki kayıp (loss) değerleri bir grafik halinde çizdirilmiştir. Kurulan mimari ve *Early Stopping* mekanizması sayesinde yüksek doğruluk oranına ve asgari hata oranına (MAE) ulaşılmıştır.

---

> *"Başarı tesadüf değildir, ne kadar çalıştığınızla olduğu kadar nasıl ve hangi şartlar altında çalıştığınızla da ilgilidir."*
