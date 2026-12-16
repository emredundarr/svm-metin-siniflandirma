"""Demo: metin yapıştır, kategoriyi gör.  Çalıştırma: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

from src.config import MODEL_FILE
from src.preprocess import clean

st.set_page_config(page_title="SVM Haber Sınıflandırma", page_icon="📰")
st.title("📰 Türkçe Haber Sınıflandırma (SVM)")
st.caption("TTC4900 ile eğitilmiş model: siyaset, dünya, ekonomi, kültür, sağlık, spor, teknoloji")

if not MODEL_FILE.exists():
    st.error("Model dosyası bulunamadı. Önce proje kökünde `python main.py` komutunu çalıştırın.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


model = load_model()
svm = model.named_steps["svm"]
st.sidebar.markdown(f"**Model:** `{type(svm).__name__}`  \n**Özellik sayısı:** {svm.n_features_in_}")

text = st.text_area("Haber metnini yapıştırın", height=220,
                    placeholder="Örn: Merkez Bankası faiz kararını açıkladı, dolar kuru geriledi...")

if st.button("Sınıflandır", type="primary"):
    if not clean(text):
        st.warning("Ön işlemeden sonra hiç kelime kalmadı. Lütfen daha uzun bir Türkçe metin girin.")
    else:
        label = model.predict([text])[0]
        scores = pd.Series(model.decision_function([text])[0], index=model.classes_)
        st.success(f"Tahmin edilen kategori: **{label}**")
        st.subheader("Sınıf karar puanları")
        st.bar_chart(scores.sort_values(ascending=False))
        st.caption("Puan, metnin o sınıfın hiperdüzlemine göre konumudur; olasılık değildir. "
                   "En yüksek puan tahmin edilen sınıftır.")
        with st.expander("Ön işlenmiş metin (modelin gördüğü)"):
            st.write(clean(text))
