import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Modeli Yükle
@st.cache_resource
def load_model():
    return joblib.load("lgbm_model_insurance.pkl")

model = load_model()

# 2. Modelin Beklediği TAM Liste (Tam 45 Özellik)
# Veri sözlüğündeki tüm olasılıklar eklenerek 45'e tamamlanmıştır.
MODEL_COLUMNS = [
    'Age', 'Annual Income', 'Health Score', 'Credit Score', 
    'Insurance Duration', 'Previous Claims', 'Vehicle Age', 'Number of Dependents',
    'Gender_Female', 'Gender_Male', 
    'Marital Status_Divorced', 'Marital Status_Married', 'Marital Status_Single',
    'Education Level_Bachelor\'s', 'Education Level_High School', 'Education Level_Master\'s', 'Education Level_PhD',
    'Occupation_Employed', 'Occupation_Self-Employed', 'Occupation_Student', 'Occupation_Unemployed', 'Occupation_Freelancer', 'Occupation_Retired',
    'Location_Rural', 'Location_Suburban', 'Location_Urban',
    'Policy Type_Basic', 'Policy Type_Comprehensive', 'Policy Type_Premium',
    'Customer Feedback_Average', 'Customer Feedback_Good', 'Customer Feedback_Poor',
    'Smoking Status_No', 'Smoking Status_Yes',
    'Exercise Frequency_Daily', 'Exercise Frequency_Monthly', 'Exercise Frequency_Rarely', 'Exercise Frequency_Weekly',
    'Property Type_Apartment', 'Property Type_Condo', 'Property Type_House',
    'Property Type_Townhouse', 'Exercise Frequency_Never', 'Customer Feedback_Excellent', 'Education Level_Vocational'
]

# 3. Sayfa Ayarları
st.set_page_config(page_title="Sigorta Prim Tahmini", layout="wide")
st.title("🛡️ Sigorta Prim Tahmin Sistemi")

# 4. Giriş Alanları
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Kişisel Bilgiler")
    age = st.slider("Yaş", 18, 64, 41)
    income = st.number_input("Yıllık Gelir ($)", value=32000)
    gender = st.selectbox("Cinsiyet", ["Male", "Female"])
    marital = st.selectbox("Medeni Durum", ["Married", "Single", "Divorced"])
    edu = st.selectbox("Eğitim", ["Bachelor's", "High School", "Master's", "PhD", "Vocational"])

with col2:
    st.subheader("📋 Poliçe ve Bölge")
    p_type = st.selectbox("Poliçe Türü", ["Basic", "Comprehensive", "Premium"])
    duration = st.slider("Sigorta Süresi (Yıl)", 1, 9, 5)
    claims = st.slider("Geçmiş Hasar Sayısı", 0, 9, 1)
    location = st.selectbox("Bölge", ["Urban", "Suburban", "Rural"])
    occupation = st.selectbox("Meslek", ["Employed", "Self-Employed", "Student", "Unemployed", "Freelancer", "Retired"])

with col3:
    st.subheader("🏥 Sağlık ve Risk")
    health = st.slider("Sağlık Puanı", 0, 100, 25)
    credit = st.slider("Kredi Notu", 300, 850, 600)
    v_age = st.slider("Araç Yaşı", 0, 19, 10)
    smoke = st.radio("Sigara Kullanımı", ["No", "Yes"])
    exercise = st.selectbox("Egzersiz", ["Weekly", "Monthly", "Daily", "Rarely", "Never"])

# 5. Tahmin
st.divider()
if st.button("🚀 Prim Tutarını Hesapla", use_container_width=True):
    try:
        # Ham veriyi oluştur
        raw_df = pd.DataFrame([{
            'Age': age, 'Annual Income': income, 'Health Score': health,
            'Credit Score': credit, 'Insurance Duration': duration,
            'Previous Claims': claims, 'Vehicle Age': v_age,
            'Number of Dependents': 2, 'Gender': gender, 'Marital Status': marital,
            'Education Level': edu, 'Occupation': occupation,
            'Location': location, 'Policy Type': p_type,
            'Smoking Status': smoke, 'Exercise Frequency': exercise,
            'Customer Feedback': 'Average', 'Property Type': 'House'
        }])

        # One-Hot Encoding
        encoded_df = pd.get_dummies(raw_df)

        # 45 Sütunluk Şablona Zorla
        final_df = encoded_df.reindex(columns=MODEL_COLUMNS, fill_value=0)

        # Tahmin yap
        pred_log = model.predict(final_df)
        final_premium = np.expm1(pred_log)[0]

        st.success(f"### Tahmin Edilen Yıllık Prim: {final_premium:,.2f} TL")
      
        
    except Exception as e:
        st.error(f"Hata Detayı: {e}")