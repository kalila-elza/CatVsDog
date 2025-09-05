import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

# ============ CONFIGURASI ============
st.set_page_config(page_title="🐾 Pet Finder - Cat vs Dog", page_icon="🐾", layout="wide")

# ============ NAVBAR ============
menu = st.sidebar.radio("Navigasi", ["🏠 Home", "🔍 Predict", "ℹ️ About"])

# ============ CACHE MODEL ============
@st.cache_resource
def load_catdog_model(model_name):
    if model_name == "MobileNetV2":
        return load_model("mobilenetv2_catdog.h5")
    elif model_name == "ResNet50":
        return load_model("resnet50_catdog.h5")
    return None

# ============ DATA KELAS & DESKRIPSI ============
class_names = ["Cat", "Dog"]
descriptions = {
    "Cat": {
        "origin": "Diperkirakan berasal dari Afrika dan Timur Tengah.",
        "fact": "Kucing bisa melompat hingga 6 kali panjang tubuhnya."
    },
    "Dog": {
        "origin": "Domestikasi dari serigala sekitar 15.000 tahun lalu.",
        "fact": "Anjing punya indra penciuman 40 kali lebih kuat dari manusia."
    }
}

# ===============================================
# ============ HALAMAN HOME ============
if menu == "🏠 Home":
    st.title("🐾 Pet Finder – Cat vs Dog Classifier")
    st.markdown("""
    Aplikasi ini membantu Anda mengidentifikasi apakah hewan pada gambar adalah **Kucing** atau **Anjing**.  
    **Konsep:**  
    - CCTV menangkap gambar → Upload ke sistem → AI mengenali apakah peliharaan Anda terdeteksi.  
    - Jika cocok, Anda akan tahu **hewan tersebut ditemukan**.  
    """)
    st.image("https://images.unsplash.com/photo-1574158622682-e40e69881006", caption="Pet Finder Concept", use_column_width=True)
    st.markdown("Pilih menu **Predict** untuk mencoba deteksi!")

# ===============================================
# ============ HALAMAN PREDICT ============
elif menu == "🔍 Predict":
    st.title("🔍 Deteksi Hewan: Cat atau Dog?")
    st.markdown("Unggah gambar hewan peliharaan atau CCTV Anda untuk analisis.")

    # Pilihan model
    model_choice = st.selectbox("Pilih Model:", ["MobileNetV2", "ResNet50"])
    model = load_catdog_model(model_choice)

    uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"], key="predict_upload")

    if uploaded_file is not None:
        # Tampilkan gambar
        img = Image.open(uploaded_file)
        st.image(img, caption="Gambar yang diunggah", use_column_width=True)

        # Preprocessing
        img_tensor = tf.image.resize(img, (224, 224))
        img_tensor = img_tensor / 255.0
        img_tensor = np.expand_dims(img_tensor, axis=0)

        # Prediksi
        prediction = model.predict(img_tensor)
        predicted_index = np.argmax(prediction)
        predicted_class = class_names[predicted_index]
        confidence = np.max(prediction) * 100

        st.write("---")
        st.subheader("📌 Hasil Prediksi")
        st.success(f"Hewan ini adalah **{predicted_class}** dengan keyakinan **{confidence:.2f}%**.")

        # Keunikan & Deskripsi
        desc = descriptions[predicted_class]
        st.markdown(f"""
        **Asal Usul:** {desc['origin']}  
        **Fakta Menarik:** {desc['fact']}  
        """)

        # Simulasi Pet Finder + Lokasi
        if confidence > 70:
            st.info(f"✅ Peliharaan Anda terdeteksi sebagai **{predicted_class}**! CCTV menemukan hewan ini.")

            # Simulasi lokasi CCTV (acak di sekitar Jakarta)
            import pandas as pd
            import random
            center_lat, center_lon = -6.200000, 106.816666  # Jakarta
            random_lat = center_lat + random.uniform(-0.01, 0.01)
            random_lon = center_lon + random.uniform(-0.01, 0.01)

            st.subheader("📍 Lokasi Deteksi")
            st.markdown("Hewan ini terdeteksi oleh CCTV di lokasi berikut:")
            df = pd.DataFrame({"lat": [random_lat], "lon": [random_lon]})
            st.map(df, zoom=14)
        else:
            st.warning("⚠ Sistem tidak terlalu yakin. Coba unggah foto yang lebih jelas.")

# ===============================================
# ============ HALAMAN ABOUT ============
elif menu == "ℹ️ About":
    st.title("ℹ️ Tentang Aplikasi")
    st.markdown("""
    Aplikasi ini merupakan proyek **Pet Finder** yang memanfaatkan **AI Image Classification** untuk membedakan antara **kucing** dan **anjing**.  
    **Tujuan:** Membantu pemilik menemukan peliharaan mereka melalui sistem pengenalan gambar.  
    """)

    st.subheader("Fakta Unik Tentang Kucing & Anjing")
    facts = [
        "Kucing dapat tidur 12-16 jam per hari.",
        "Anjing dapat mengenali lebih dari 100 kata dan perintah.",
        "Kucing mendengkur untuk menenangkan diri.",
        "Anjing memiliki indra penciuman 40 kali lebih tajam dari manusia."
    ]
    for fact in facts:
        st.markdown(f"- {fact}")

    # Pencarian fakta
    st.write("---")
    search = st.text_input("Cari fakta tentang hewan:", key="about_search")
    normalized_search = search.lower().replace("_", " ").strip()

    if normalized_search:
        filtered_facts = [f for f in facts if normalized_search in f.lower()]
        if filtered_facts:
            st.write("Hasil pencarian:")
            for f in filtered_facts:
                st.markdown(f"- {f}")
        else:
            st.warning("Tidak ditemukan fakta yang cocok.")
