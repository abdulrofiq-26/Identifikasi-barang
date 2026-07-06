import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
import time

# Konfigurasi Halaman UI
st.set_page_config(page_title="SSIS | Neural Network", page_icon="🧠", layout="centered")

# =============================================
# CUSTOM CSS - DESAIN FUTURISTIK & CANGGIH
# =============================================
st.markdown("""
<style>
    /* ---- Import Google Font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;900&family=Rajdhani:wght@300;400;500;600;700&family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

    /* ---- Animated Gradient Background ---- */
    .stApp {
        background: linear-gradient(-45deg, #0a0a1a, #0d1b2a, #1b0a2e, #0a1628);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* ---- Floating Particles Effect (CSS only) ---- */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0; left: 0; right: 0; bottom: 0;
        background-image:
            radial-gradient(2px 2px at 20% 30%, rgba(0, 255, 255, 0.3), transparent),
            radial-gradient(2px 2px at 40% 70%, rgba(138, 43, 226, 0.25), transparent),
            radial-gradient(1px 1px at 60% 20%, rgba(255, 0, 128, 0.2), transparent),
            radial-gradient(1px 1px at 80% 80%, rgba(0, 200, 255, 0.2), transparent),
            radial-gradient(2px 2px at 10% 90%, rgba(100, 255, 218, 0.15), transparent),
            radial-gradient(1px 1px at 90% 40%, rgba(255, 100, 200, 0.15), transparent);
        pointer-events: none;
        z-index: 0;
        animation: particleFloat 20s ease-in-out infinite;
    }
    @keyframes particleFloat {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-15px); }
    }

    /* ---- Hide default Streamlit elements ---- */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }

    /* ---- Scrollbar Styling ---- */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0a0a1a; }
    ::-webkit-scrollbar-thumb { background: linear-gradient(180deg, #00f0ff, #8a2be2); border-radius: 3px; }

    /* ---- General Text Color ---- */
    .stApp, .stApp p, .stApp span, .stApp label, .stApp div {
        color: #e0e6ed !important;
    }

    /* ---- Hero Title ---- */
    .hero-title {
        font-family: 'Orbitron', monospace;
        font-size: 2.8rem;
        font-weight: 900;
        text-align: center;
        background: linear-gradient(135deg, #00f0ff, #8a2be2, #ff006e, #00f0ff);
        background-size: 300% 300%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: textGradient 4s ease infinite;
        text-shadow: 0 0 40px rgba(0, 240, 255, 0.15);
        margin-bottom: 0;
        letter-spacing: 3px;
    }
    @keyframes textGradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .hero-subtitle {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.1rem;
        text-align: center;
        color: #64ffda !important;
        letter-spacing: 5px;
        text-transform: uppercase;
        margin-top: 4px;
        opacity: 0.9;
    }

    .hero-engine {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.82rem;
        text-align: center;
        color: #5a6a7a !important;
        letter-spacing: 2px;
        margin-top: 2px;
    }

    /* ---- Neon Divider ---- */
    .neon-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #00f0ff, #8a2be2, #ff006e, transparent);
        border: none;
        margin: 25px 0;
        border-radius: 2px;
        box-shadow: 0 0 10px rgba(0, 240, 255, 0.3), 0 0 20px rgba(138, 43, 226, 0.2);
    }

    /* ---- Glassmorphism Card ---- */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 25px;
        margin: 15px 0;
        box-shadow:
            0 8px 32px rgba(0, 0, 0, 0.3),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(0, 240, 255, 0.2);
        box-shadow:
            0 8px 32px rgba(0, 0, 0, 0.3),
            0 0 15px rgba(0, 240, 255, 0.1),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
        transform: translateY(-2px);
    }

    /* ---- Result Card (Neon Glow) ---- */
    .result-card {
        background: linear-gradient(135deg, rgba(0, 240, 255, 0.05), rgba(138, 43, 226, 0.05));
        backdrop-filter: blur(25px);
        border: 1px solid rgba(0, 240, 255, 0.15);
        border-radius: 20px;
        padding: 30px;
        margin: 20px 0;
        text-align: center;
        box-shadow:
            0 0 20px rgba(0, 240, 255, 0.08),
            0 0 40px rgba(138, 43, 226, 0.05),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
        position: relative;
        overflow: hidden;
    }
    .result-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: conic-gradient(
            transparent,
            rgba(0, 240, 255, 0.03),
            transparent,
            rgba(138, 43, 226, 0.03),
            transparent
        );
        animation: rotateGlow 8s linear infinite;
    }
    @keyframes rotateGlow {
        100% { transform: rotate(360deg); }
    }

    .result-label {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.85rem;
        color: #64ffda !important;
        text-transform: uppercase;
        letter-spacing: 4px;
        margin-bottom: 8px;
        position: relative;
        z-index: 1;
    }
    .result-value {
        font-family: 'Orbitron', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00f0ff, #64ffda);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        position: relative;
        z-index: 1;
        text-shadow: 0 0 30px rgba(0, 240, 255, 0.2);
    }
    .result-confidence {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.1rem;
        color: #8a2be2 !important;
        margin-top: 6px;
        position: relative;
        z-index: 1;
    }

    /* ---- Section Header ---- */
    .section-header {
        font-family: 'Orbitron', monospace;
        font-size: 1.1rem;
        font-weight: 600;
        color: #8a8fff !important;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin: 20px 0 12px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* ---- Custom Progress Bar ---- */
    .progress-container {
        background: rgba(255, 255, 255, 0.04);
        border-radius: 10px;
        padding: 16px 20px;
        margin: 10px 0;
        border: 1px solid rgba(255, 255, 255, 0.06);
        transition: all 0.3s ease;
    }
    .progress-container:hover {
        border-color: rgba(138, 43, 226, 0.2);
        background: rgba(255, 255, 255, 0.06);
    }
    .progress-label {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.95rem;
        color: #c4d0e0 !important;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .progress-score {
        font-family: 'Orbitron', monospace;
        font-size: 0.85rem;
        color: #64ffda !important;
    }
    .progress-bar-bg {
        width: 100%;
        height: 8px;
        background: rgba(255, 255, 255, 0.06);
        border-radius: 4px;
        overflow: hidden;
    }
    .progress-bar-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 1.5s ease;
        box-shadow: 0 0 8px rgba(0, 240, 255, 0.3);
    }

    /* ---- Metric Override ---- */
    [data-testid="stMetricValue"] {
        font-family: 'Orbitron', monospace !important;
        font-size: 2.5rem !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #00f0ff, #64ffda) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }
    [data-testid="stMetricLabel"] {
        font-family: 'Rajdhani', sans-serif !important;
        font-size: 1rem !important;
        color: #64ffda !important;
        text-transform: uppercase !important;
        letter-spacing: 3px !important;
    }
    [data-testid="stMetricDelta"] {
        color: #8a2be2 !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }

    /* ---- File Uploader Styling ---- */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(0, 240, 255, 0.2) !important;
        border-radius: 16px !important;
        background: rgba(0, 240, 255, 0.02) !important;
        padding: 10px !important;
        transition: all 0.3s ease !important;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(0, 240, 255, 0.4) !important;
        background: rgba(0, 240, 255, 0.04) !important;
        box-shadow: 0 0 20px rgba(0, 240, 255, 0.08) !important;
    }

    /* ---- Button Styling ---- */
    .stButton > button[kind="primary"] {
        font-family: 'Orbitron', monospace !important;
        font-size: 0.9rem !important;
        letter-spacing: 2px !important;
        background: linear-gradient(135deg, #00f0ff, #8a2be2) !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 14px 32px !important;
        color: #fff !important;
        box-shadow: 0 4px 20px rgba(0, 240, 255, 0.25), 0 4px 20px rgba(138, 43, 226, 0.25) !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase !important;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 30px rgba(0, 240, 255, 0.35), 0 6px 30px rgba(138, 43, 226, 0.35) !important;
    }
    .stButton > button[kind="primary"]:active {
        transform: translateY(0) !important;
    }

    /* ---- Status Widget ---- */
    [data-testid="stStatusWidget"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(0, 240, 255, 0.1) !important;
        border-radius: 12px !important;
    }

    /* ---- Success Message ---- */
    .stSuccess {
        background: rgba(100, 255, 218, 0.08) !important;
        border-left: 3px solid #64ffda !important;
        border-radius: 8px !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }

    /* ---- Image Container ---- */
    [data-testid="stImage"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }

    /* ---- Sidebar (hidden for centered layout) ---- */
    .stSidebar { background: rgba(10, 10, 26, 0.95) !important; }

    /* ---- Footer Badge ---- */
    .footer-badge {
        text-align: center;
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.75rem;
        color: #3a4a5a !important;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-top: 40px;
        padding: 15px;
        border-top: 1px solid rgba(255, 255, 255, 0.04);
    }

    /* ---- Pulse animation for scan icon ---- */
    .pulse-icon {
        display: inline-block;
        animation: pulse 2s ease-in-out infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.6; transform: scale(1.1); }
    }

    /* ---- Upload Section Label ---- */
    .upload-label {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.9rem;
        color: #8a8fff !important;
        letter-spacing: 1px;
        margin-bottom: 10px;
    }

    /* ---- Stat grid ---- */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin: 15px 0;
    }
    .stat-item {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .stat-item:hover {
        border-color: rgba(0, 240, 255, 0.15);
        background: rgba(0, 240, 255, 0.03);
    }
    .stat-number {
        font-family: 'Orbitron', monospace;
        font-size: 1.3rem;
        color: #00f0ff !important;
        font-weight: 700;
    }
    .stat-desc {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.7rem;
        color: #5a6a7a !important;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Inisialisasi Model TensorFlow (MobileNetV2)
@st.cache_resource
def load_model():
    return MobileNetV2(weights='imagenet')

model = load_model()

# =============================================
# HEADER - HERO SECTION
# =============================================
st.markdown("""
<div style="padding: 20px 0 5px 0;">
    <div class="hero-title">🧠 SSIS TERMINAL</div>
    <div class="hero-subtitle">Smart Sparepart Identification System</div>
    <div class="hero-engine">⚡ Engine: TensorFlow MobileNetV2 • Method: Deep Neural Network • ImageNet 1000 Classes</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

# =============================================
# STAT GRID - System Info
# =============================================
st.markdown("""
<div class="stat-grid">
    <div class="stat-item">
        <div class="stat-number">1000+</div>
        <div class="stat-desc">Kategori Objek</div>
    </div>
    <div class="stat-item">
        <div class="stat-number">V2</div>
        <div class="stat-desc">MobileNet Gen</div>
    </div>
    <div class="stat-item">
        <div class="stat-number">224px</div>
        <div class="stat-desc">Input Matrix</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

# =============================================
# UPLOAD SECTION
# =============================================
st.markdown('<div class="upload-label">📂 UPLOAD VISUAL TARGET</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Masukkan gambar sparepart (JPG/PNG)", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if uploaded_file is not None:
    # Tampilkan gambar dalam glass card
    image = Image.open(uploaded_file)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.image(image, caption='🔒 Target Visual Terkunci', use_column_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    # Tombol Eksekusi
    if st.button("⚡ INISIASI PEMINDAIAN NEURAL", type="primary", use_container_width=True):

        # Animasi status yang terkesan canggih
        with st.status("🔄 Menginisiasi sistem pengenalan citra...", expanded=True) as status:
            st.write("⏳ Mempersiapkan array matriks visual...")
            time.sleep(0.5)

            # Pre-processing
            img = image.resize((224, 224))
            img_array = np.array(img)
            if img_array.shape[-1] == 4:
                img_array = img_array[..., :3]
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            st.write("🧬 Mengekstraksi fitur neural network...")
            time.sleep(0.7)

            st.write("🔍 Mencocokkan pola pada database ImageNet...")
            # Prediksi
            predictions = model.predict(img_array)
            decoded_predictions = decode_predictions(predictions, top=5)[0]
            time.sleep(0.5)

            st.write("✅ Finalisasi dan kompilasi hasil...")
            time.sleep(0.3)

            status.update(label="✅ Pemindaian Neural Selesai!", state="complete", expanded=False)

        # =============================================
        # HASIL ANALISIS
        # =============================================
        st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

        st.success("🎯 Sistem berhasil mengidentifikasi objek visual.")

        # Hasil Utama - Neon Result Card
        top_pred = decoded_predictions[0]
        top_label = top_pred[1].replace('_', ' ').upper()
        top_score = top_pred[2] * 100

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">⚡ Klasifikasi Terkuat</div>
            <div class="result-value">{top_label}</div>
            <div class="result-confidence">Tingkat Kepercayaan: {top_score:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # Analisis Alternatif dengan Progress Bar kustom
        st.markdown('<div class="section-header">📊 Analisis Alternatif</div>', unsafe_allow_html=True)

        # Gradient colors untuk setiap bar
        gradient_colors = [
            "linear-gradient(90deg, #8a2be2, #b44dff)",
            "linear-gradient(90deg, #ff006e, #ff5ca1)",
            "linear-gradient(90deg, #00b4d8, #00f0ff)",
            "linear-gradient(90deg, #ff8c00, #ffba49)",
        ]

        for i, pred in enumerate(decoded_predictions[1:]):
            label = pred[1].replace('_', ' ').title()
            score = pred[2] * 100
            color = gradient_colors[i % len(gradient_colors)]

            st.markdown(f"""
            <div class="progress-container">
                <div class="progress-label">
                    <span>{label}</span>
                    <span class="progress-score">{score:.2f}%</span>
                </div>
                <div class="progress-bar-bg">
                    <div class="progress-bar-fill" style="width: {score}%; background: {color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

# =============================================
# FOOTER
# =============================================
st.markdown("""
<div class="footer-badge">
    SSIS Terminal v2.0 • Powered by TensorFlow & Streamlit • Neural Network Engine
</div>
""", unsafe_allow_html=True)