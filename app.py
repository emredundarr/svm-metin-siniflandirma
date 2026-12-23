"""Demo: metin yapıştır, kategoriyi gör.  Çalıştırma: streamlit run app.py"""
import streamlit as st

from src.classifier import NewsClassifier
from src.config import DISPLAY_NAMES

st.set_page_config(page_title="SVM Haber Sınıflandırma", page_icon="📰")
st.title("📰 Türkçe Haber Sınıflandırma (SVM)")
st.caption("TTC4900 ile eğitilmiş model: siyaset, dünya, ekonomi, kültür, sağlık, spor, teknoloji")


@st.cache_resource
def load_classifier() -> NewsClassifier:
    return NewsClassifier.load()


try:
    clf = load_classifier()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.sidebar.markdown(f"**Model:** `{clf.model_name}`  \n**Özellik sayısı:** {clf.n_features}")

text = st.text_area("Haber metnini yapıştırın", height=220,
                    placeholder="Örn: Merkez Bankası faiz kararını açıkladı, dolar kuru geriledi...")

if st.button("Sınıflandır", type="primary"):
    try:
        label, scores = clf.predict(text)
    except ValueError:
        st.warning("Ön işlemeden sonra hiç kelime kalmadı. Lütfen daha uzun bir Türkçe metin girin.")
    else:
        st.success(f"Tahmin edilen kategori: **{DISPLAY_NAMES.get(label, label)}**")
        st.subheader("Sınıf karar puanları")
        st.bar_chart(scores.rename(index=DISPLAY_NAMES))
        st.caption("Puan, metnin o sınıfın hiperdüzlemine göre konumudur; olasılık değildir. "
                   "En yüksek puan tahmin edilen sınıftır.")
        with st.expander("Ön işlenmiş metin (modelin gördüğü)"):
            st.write(clf.preprocess(text))
