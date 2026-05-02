# Kaggle S4E12- 🛡️ Sigorta Prim Tahmin Sistemi

Bu proje, Kaggle üzerindeki **Insurance Dataset Regression** yarışması için geliştirilmiş, yüksek performanslı bir makine öğrenmesi uygulamasıdır. Yaklaşık 1.2 milyon satırlık veri seti kullanılarak eğitilen model, kullanıcıların kişisel ve poliçe bilgilerine göre yıllık sigorta prim tutarını tahmin eder.

## 🚀 Model Performansı
*   **Algoritma:** LGBMRegressor (LightGBM)
*   **Değerlendirme Metriği:** RMSLE (Root Mean Squared Logarithmic Error)
*   **Elde Edilen Skor:** 1.01700
*   **Veri Seti Boyutu:** 1.2 Milyon Satır

## 🛠️ Kurulum

1. Bu projeyi bilgisayarınıza indirin.
2. Gerekli kütüphaneleri yükleyin:
   pip install -r requirements.txt
3. Uygulamayı başlatın:
   streamlit run app.py


## 📊 Veri Seti Hakkında
Model, aşağıdaki temel özellikler üzerinden risk analizi yapmaktadır:
*   **Demografik:** Yaş (18-64), Cinsiyet, Meslek, Eğitim Durumu, Medeni Durum.
*   **Finansal:** Yıllık Gelir, Kredi Notu.
*   **Risk Faktörleri:** Sağlık Puanı, Sigara Kullanımı, Geçmiş Hasar Kayıtları, Araç Yaşı.
*   **Poliçe Detayları:** Poliçe Türü (Basic, Comprehensive, Premium), Sigortalılık Süresi.

## 🗂️ Dosya Yapısı
*   `app.py`: Streamlit arayüz kodu.
*   `lgbm_model_insurance.pkl`: Eğitilmiş ve kaydedilmiş LightGBM modeli.
*   `requirements.txt`: Gerekli Python kütüphaneleri.
*   `Regression_with_an_Insurance_Dataset.ipynb`: Modelin eğitim süreçlerini içeren defter.