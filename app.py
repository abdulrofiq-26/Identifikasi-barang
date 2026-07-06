import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
import time

# Konfigurasi Halaman UI
st.set_page_config(page_title="SSIS | Neural Network", page_icon="⚙️", layout="centered")

# Kustomisasi CSS untuk membuat teks status/hasil lebih besar dan terbaca jelas
st.markdown("""
    <style>
    [data-testid="stMetricValue"] {
        font-size: 3.5rem !important;
        font-weight: 800 !important;
        color: #00ADB5 !important; /* Warna cyan futuristik */
    }
    [data-testid="stMetricLabel"] {
        font-size: 1.2rem !important;
        font-weight: bold !important;
        text-transform: uppercase;
    }
    hr {
        border-color: #333 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Inisialisasi Model TensorFlow (MobileNetV2)
@st.cache_resource
def load_model():
    return MobileNetV2(weights='imagenet')

model = load_model()

# Header Aplikasi yang Lebih Modern
st.markdown("<h1 style='text-align: center;'>⚙️ SSIS Terminal</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: #00ADB5;'>Smart Sparepart Identification System</h4>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 14px; color: gray;'>Engine: TensorFlow MobileNetV2 | Method: Pure Image Recognition</p>", unsafe_allow_html=True)
st.divider()

# Area Upload Gambar
uploaded_file = st.file_uploader("📂 Masukkan Visual Sparepart (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Tampilkan gambar
    image = Image.open(uploaded_file)
    st.image(image, caption='Target Visual Terkunci', use_column_width=True)
    
    st.divider()
    
    # Tombol Eksekusi
    if st.button("🚀 Inisiasi Pemindaian Sparepart", type="primary", use_container_width=True):
        
        # Animasi status yang terkesan canggih
        with st.status("Menginisiasi sistem pengenalan citra...", expanded=True) as status:
            st.write("Mempersiapkan array matriks visual...")
            time.sleep(0.6) # Jeda untuk efek animasi
            
            # Pre-processing
            img = image.resize((224, 224))
            img_array = np.array(img)
            if img_array.shape[-1] == 4:
                img_array = img_array[..., :3]
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)
            
            st.write("Mengekstraksi fitur neural network...")
            time.sleep(0.8)
            
            st.write("Mencocokkan pola pada database TensorFlow...")
            # Prediksi
            predictions = model.predict(img_array)
            decoded_predictions = decode_predictions(predictions, top=3)[0]
            time.sleep(0.6)
            
            status.update(label="Pemindaian Selesai!", state="complete", expanded=False)

        # Hasil Analisis
        st.success("Sistem berhasil mengidentifikasi objek.")
        st.markdown("### 🎯 Identifikasi Utama:")
        
        top_pred = decoded_predictions[0]
        top_label = top_pred[1].replace('_', ' ').upper()
        top_score = top_pred[2] * 100
        
        # Output dengan font sangat besar dari CSS
        st.metric(label="KLASIFIKASI TERKUAT", value=top_label, delta=f"Tingkat Kepercayaan: {top_score:.2f}%")
        
        st.markdown("### 📊 Analisis Alternatif:")
        # Menggunakan progress bar untuk alternatif agar terlihat seperti dashboard analisis data
        for i, pred in enumerate(decoded_predictions[1:]):
            label = pred[1].replace('_', ' ').title()
            score = pred[2] * 100
            st.write(f"**{label}**")
            st.progress(int(score), text=f"Akurasi: {score:.2f}%")
            # lasml