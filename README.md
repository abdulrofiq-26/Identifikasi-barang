# ⚙️ SSIS Terminal — Smart Sparepart Identification System

> Aplikasi berbasis **Streamlit** dan **TensorFlow MobileNetV2** untuk mengidentifikasi dan mengklasifikasikan gambar sparepart secara otomatis menggunakan teknologi *Deep Learning*.

---

## 📋 Daftar Isi

- [Spesifikasi Aplikasi](#-spesifikasi-aplikasi)
- [Prasyarat Sistem](#-prasyarat-sistem)
- [Cara Menjalankan Program](#-cara-menjalankan-program)
- [Struktur Proyek](#-struktur-proyek)
- [Laporan Aplikasi](#-laporan-aplikasi)
  - [a) Judul Aplikasi](#a-judul-aplikasi)
  - [b) Latar Belakang dan Permasalahan](#b-latar-belakang-dan-permasalahan)
  - [c) Tujuan Aplikasi](#c-tujuan-aplikasi)
  - [d) Topik dan API/Framework yang Digunakan](#d-topik-dan-apiframework-yang-digunakan)
  - [e) Deskripsi Fitur-Fitur Aplikasi](#e-deskripsi-fitur-fitur-aplikasi)
  - [f) Diagram/Alur Proses Aplikasi](#f-diagramalur-proses-aplikasi)
  - [g) Rancangan Antarmuka (UI)](#g-rancangan-antarmuka-ui)
  - [h) Penjelasan Implementasi API/Framework pada Setiap Fitur](#h-penjelasan-implementasi-apiframework-pada-setiap-fitur)

---

## 🔧 Spesifikasi Aplikasi

| Komponen              | Detail                                                  |
|-----------------------|---------------------------------------------------------|
| **Bahasa Pemrograman** | Python 3.x                                              |
| **Framework Web**      | Streamlit v1.58.0                                       |
| **Model AI**           | TensorFlow 2.21.0 — MobileNetV2 (pre-trained ImageNet) |
| **Library Gambar**     | Pillow (PIL) v12.3.0                                    |
| **Komputasi Numerik**  | NumPy v2.2.6                                            |
| **Cloud Service**      | Google Cloud Platform (Service Account untuk Vision API)|
| **Format Input**       | JPG, JPEG, PNG                                          |
| **Resolusi Model**     | 224 × 224 piksel                                        |
| **Jumlah Kelas**       | 1.000 kelas (ImageNet dataset)                          |
| **Output**             | Top-3 prediksi dengan tingkat kepercayaan (%)           |

---

## 📦 Prasyarat Sistem

Pastikan Anda memiliki software berikut terinstal di komputer:

- **Python** versi 3.9 atau lebih baru → [Download Python](https://www.python.org/downloads/)
- **pip** (biasanya sudah terinstal bersama Python)
- **Git** (opsional, jika ingin clone dari repository)

---

## 🚀 Cara Menjalankan Program

### 1. Clone atau Download Proyek

```bash
# Jika menggunakan Git
git clone <URL_REPOSITORY>
cd "Komputasi awan"

# Atau download manual dan ekstrak ke folder yang diinginkan
```

### 2. Buat Virtual Environment

```bash
# Membuat virtual environment
python -m venv venv
```

### 3. Aktifkan Virtual Environment

```bash
# Windows (Command Prompt)
venv\Scripts\activate

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

### 4. Install Dependensi

```bash
pip install streamlit tensorflow pillow numpy google-cloud-vision
```

Atau jika tersedia file `requirements.txt`:
```bash
pip install -r requirements.txt
```

<details>
<summary>📄 Daftar Dependensi Utama</summary>

| Package               | Versi    | Fungsi                                  |
|-----------------------|----------|-----------------------------------------|
| `streamlit`           | 1.58.0   | Framework antarmuka web                 |
| `tensorflow`          | 2.21.0   | Deep learning / model MobileNetV2       |
| `pillow`              | 12.3.0   | Pemrosesan gambar                       |
| `numpy`               | 2.2.6    | Komputasi array dan matriks             |
| `google-cloud-vision` | 3.15.0   | Google Cloud Vision API client          |
| `google-auth`         | 2.55.1   | Autentikasi Google Cloud                |

</details>

### 5. Konfigurasi Google Cloud (Opsional)

Pastikan file kredensial service account (`komputasi-awan-501315-4e19bc4d5b93.json`) berada di dalam folder proyek. Jika menggunakan Google Cloud Vision API, set environment variable:

```bash
# Windows
set GOOGLE_APPLICATION_CREDENTIALS=komputasi-awan-501315-4e19bc4d5b93.json

# macOS / Linux
export GOOGLE_APPLICATION_CREDENTIALS=komputasi-awan-501315-4e19bc4d5b93.json
```

### 6. Jalankan Aplikasi

```bash
streamlit run app.py
```

### 7. Akses Aplikasi

Setelah perintah di atas dijalankan, buka browser dan akses:

```
🌐 Local URL:    http://localhost:8501
🌐 Network URL:  http://<IP_ANDA>:8501
```

### 8. Cara Menggunakan

1. **Upload Gambar** — Klik tombol "📂 Masukkan Visual Sparepart" dan pilih file gambar (JPG/PNG).
2. **Lihat Preview** — Gambar yang di-upload akan ditampilkan di halaman.
3. **Mulai Pemindaian** — Klik tombol "🚀 Inisiasi Pemindaian Sparepart".
4. **Tunggu Proses** — Sistem akan menampilkan animasi status proses identifikasi.
5. **Lihat Hasil** — Hasil klasifikasi utama dan 2 alternatif akan ditampilkan beserta tingkat kepercayaannya.

---

## 📁 Struktur Proyek

```
Komputasi awan/
├── app.py                                      # File utama aplikasi Streamlit
├── komputasi-awan-501315-4e19bc4d5b93.json     # Kredensial GCP Service Account
├── venv/                                       # Virtual environment Python
└── README.md                                   # Dokumentasi proyek (file ini)
```

---

---

# 📝 LAPORAN APLIKASI

---

## a) Judul Aplikasi

### **SSIS Terminal — Smart Sparepart Identification System**

**Subtitle:** Sistem Identifikasi Sparepart Cerdas Berbasis *Deep Learning* dengan Antarmuka Web Streamlit

---

## b) Latar Belakang dan Permasalahan

### Latar Belakang

Di era industri modern, identifikasi dan klasifikasi komponen sparepart merupakan proses yang krusial dalam manajemen inventaris, pemeliharaan mesin, dan rantai pasok. Secara tradisional, proses identifikasi sparepart dilakukan secara manual oleh teknisi yang memerlukan pengetahuan mendalam tentang berbagai jenis komponen. Hal ini tidak hanya memakan waktu, tetapi juga rentan terhadap kesalahan manusia (*human error*).

Perkembangan teknologi **Komputasi Awan (Cloud Computing)** dan **Kecerdasan Buatan (Artificial Intelligence)** memberikan peluang besar untuk mengotomatisasi proses identifikasi visual. Dengan memanfaatkan model *deep learning* yang telah dilatih pada jutaan gambar, sistem dapat mengenali dan mengklasifikasikan objek secara otomatis dengan akurasi yang tinggi.

### Permasalahan

1. **Identifikasi manual yang lambat** — Proses pengenalan sparepart secara visual oleh manusia membutuhkan waktu dan keahlian khusus.
2. **Keterbatasan pengetahuan** — Tidak semua teknisi mengenal seluruh jenis sparepart yang tersedia, terutama untuk komponen yang jarang digunakan.
3. **Potensi kesalahan** — Identifikasi manual memiliki risiko salah klasifikasi yang dapat mengakibatkan penggunaan komponen yang tidak tepat.
4. **Kebutuhan aksesibilitas** — Diperlukan sistem yang mudah diakses dari berbagai perangkat melalui web browser tanpa instalasi perangkat lunak khusus.

---

## c) Tujuan Aplikasi

1. **Mengembangkan sistem identifikasi visual otomatis** yang mampu mengenali dan mengklasifikasikan gambar sparepart menggunakan teknologi *deep learning*.
2. **Menyediakan antarmuka web yang intuitif** dan mudah digunakan oleh pengguna tanpa keahlian teknis mendalam.
3. **Mengimplementasikan model MobileNetV2** yang telah *pre-trained* pada dataset ImageNet untuk melakukan klasifikasi gambar secara real-time.
4. **Menerapkan konsep Komputasi Awan** dengan memanfaatkan Google Cloud Platform sebagai infrastruktur pendukung.
5. **Memberikan hasil prediksi yang informatif** berupa Top-3 klasifikasi beserta tingkat kepercayaan dalam format visual yang mudah dipahami.

---

## d) Topik dan API/Framework yang Digunakan

### Topik Utama

**Komputasi Awan (Cloud Computing)** — Pemanfaatan layanan cloud computing dan artificial intelligence untuk membangun aplikasi web identifikasi gambar.

### Framework dan Library

| No | Teknologi            | Versi    | Kategori             | Peran                                                                 |
|----|----------------------|----------|----------------------|-----------------------------------------------------------------------|
| 1  | **Streamlit**        | 1.58.0   | Web Framework        | Membangun antarmuka pengguna web interaktif                          |
| 2  | **TensorFlow**       | 2.21.0   | Deep Learning        | Menyediakan model MobileNetV2 untuk klasifikasi gambar               |
| 3  | **Keras**            | 3.12.3   | High-level API       | API tingkat tinggi untuk memuat dan menggunakan model neural network  |
| 4  | **Pillow (PIL)**     | 12.3.0   | Image Processing     | Membuka, memanipulasi, dan mengubah ukuran gambar                    |
| 5  | **NumPy**            | 2.2.6    | Numerical Computing  | Operasi array dan pre-processing data gambar                         |

### Cloud Service

| No | Layanan                       | Peran                                                           |
|----|-------------------------------|-----------------------------------------------------------------|
| 1  | **Google Cloud Platform**     | Platform cloud utama untuk infrastruktur                        |
| 2  | **GCP Service Account**       | Autentikasi dan otorisasi akses ke layanan Google Cloud         |
| 3  | **Google Cloud Vision API**   | API cloud untuk analisis dan pengenalan gambar (tersedia)       |

### Model Deep Learning

| Aspek              | Detail                                                                           |
|--------------------|----------------------------------------------------------------------------------|
| **Arsitektur**     | MobileNetV2 — arsitektur CNN ringan yang dioptimasi untuk perangkat mobile        |
| **Dataset**        | ImageNet (14+ juta gambar, 1.000 kelas)                                          |
| **Input**          | Gambar 224×224 piksel, 3 channel (RGB)                                           |
| **Output**         | Probabilitas untuk 1.000 kelas objek                                             |
| **Keunggulan**     | Ringan, cepat, akurat — cocok untuk deployment berbasis web                      |

---

## e) Deskripsi Fitur-Fitur Aplikasi

### Fitur 1: Upload Gambar Sparepart 📂

- **Deskripsi:** Pengguna dapat mengunggah gambar sparepart dalam format JPG, JPEG, atau PNG melalui komponen file uploader Streamlit.
- **Fungsionalitas:** Sistem menerima file gambar dan menampilkan preview di halaman utama.
- **Teknologi:** `st.file_uploader()`, `PIL.Image.open()`

### Fitur 2: Preview Visual Gambar 🖼️

- **Deskripsi:** Setelah gambar diunggah, sistem menampilkan gambar tersebut di halaman aplikasi sehingga pengguna dapat memverifikasi gambar yang akan dianalisis.
- **Fungsionalitas:** Gambar ditampilkan dengan lebar penuh (*responsive*) beserta caption.
- **Teknologi:** `st.image()` dengan parameter `use_column_width=True`

### Fitur 3: Pemindaian / Identifikasi Citra 🚀

- **Deskripsi:** Fitur utama yang melakukan proses identifikasi gambar menggunakan model MobileNetV2. Pengguna mengklik tombol untuk memulai proses.
- **Fungsionalitas:**
  - Pre-processing gambar (resize 224×224, konversi RGBA→RGB, normalisasi)
  - Prediksi menggunakan model neural network
  - Decoding hasil prediksi menjadi label yang dapat dibaca
- **Teknologi:** `MobileNetV2`, `preprocess_input()`, `model.predict()`, `decode_predictions()`

### Fitur 4: Animasi Status Proses ⏳

- **Deskripsi:** Selama proses identifikasi berjalan, sistem menampilkan animasi status langkah-langkah yang sedang dilakukan, memberikan kesan profesional dan informatif.
- **Fungsionalitas:**
  - "Mempersiapkan array matriks visual..."
  - "Mengekstraksi fitur neural network..."
  - "Mencocokkan pola pada database TensorFlow..."
- **Teknologi:** `st.status()`, `st.write()`, `time.sleep()`

### Fitur 5: Tampilan Hasil Klasifikasi Utama 🎯

- **Deskripsi:** Hasil identifikasi utama ditampilkan dalam format metrik besar dan menonjol, mencakup nama klasifikasi dan persentase tingkat kepercayaan.
- **Fungsionalitas:** Menampilkan prediksi teratas dengan font besar dan warna cyan futuristik.
- **Teknologi:** `st.metric()` dengan CSS kustom

### Fitur 6: Analisis Alternatif dengan Progress Bar 📊

- **Deskripsi:** Selain hasil utama, sistem menampilkan 2 prediksi alternatif dalam bentuk progress bar, memberikan perspektif analisis yang lebih komprehensif.
- **Fungsionalitas:** Menampilkan label dan akurasi untuk setiap prediksi alternatif.
- **Teknologi:** `st.progress()`, `st.write()`

### Fitur 7: Caching Model untuk Performa ⚡

- **Deskripsi:** Model MobileNetV2 di-cache saat pertama kali dimuat sehingga tidak perlu diunduh ulang setiap kali halaman di-refresh, mengoptimalkan performa aplikasi.
- **Fungsionalitas:** Caching resource menggunakan dekorator Streamlit.
- **Teknologi:** `@st.cache_resource`

### Fitur 8: Antarmuka UI Modern 🎨

- **Deskripsi:** Tampilan aplikasi dirancang dengan CSS kustom yang memberikan kesan futuristik dan profesional, termasuk font besar, warna cyan (#00ADB5), dan tata letak terpusat.
- **Fungsionalitas:** Kustomisasi tampilan metrik, divider, dan header.
- **Teknologi:** `st.markdown()` dengan `unsafe_allow_html=True`, CSS kustom

---

## f) Diagram/Alur Proses Aplikasi

### Alur Proses Utama

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ALUR PROSES SSIS                             │
└─────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐
  │   PENGGUNA   │
  │  Buka App    │
  └──────┬───────┘
         │
         ▼
  ┌──────────────────┐
  │ Streamlit Server  │
  │ (localhost:8501)  │
  └──────┬───────────┘
         │
         ▼
  ┌──────────────────┐     Tidak
  │ Upload Gambar?   │──────────────► Menunggu Input
  │ (JPG/PNG)        │
  └──────┬───────────┘
         │ Ya
         ▼
  ┌──────────────────┐
  │ Tampilkan Preview │
  │ Gambar            │
  └──────┬───────────┘
         │
         ▼
  ┌──────────────────┐     Tidak
  │ Klik Tombol      │──────────────► Menunggu Klik
  │ "Pemindaian"?    │
  └──────┬───────────┘
         │ Ya
         ▼
  ┌──────────────────────────────────────────┐
  │         PRE-PROCESSING GAMBAR            │
  │                                          │
  │  1. Resize → 224 × 224 piksel            │
  │  2. Konversi RGBA → RGB (jika perlu)     │
  │  3. Expand dimensi (batch)               │
  │  4. Normalisasi (preprocess_input)       │
  └──────────────┬───────────────────────────┘
                 │
                 ▼
  ┌──────────────────────────────────────────┐
  │         INFERENSI MODEL                  │
  │                                          │
  │  MobileNetV2.predict(img_array)          │
  │  ↓                                       │
  │  decode_predictions(predictions, top=3)  │
  └──────────────┬───────────────────────────┘
                 │
                 ▼
  ┌──────────────────────────────────────────┐
  │         TAMPILAN HASIL                   │
  │                                          │
  │  🎯 Klasifikasi Utama (st.metric)       │
  │  📊 2 Alternatif (st.progress)          │
  │  ✅ Tingkat Kepercayaan (%)             │
  └──────────────────────────────────────────┘
```

### Diagram Arsitektur Sistem

```
┌─────────────────────────────────────────────────────────────────┐
│                      CLIENT (Web Browser)                       │
│                     http://localhost:8501                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │ HTTP Request
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT SERVER (app.py)                     │
│                                                                 │
│  ┌─────────────┐  ┌─────────────────┐  ┌───────────────────┐   │
│  │  UI Layer   │  │ Processing Layer│  │   Model Layer     │   │
│  │             │  │                 │  │                   │   │
│  │ • Header    │  │ • PIL Image     │  │ • MobileNetV2     │   │
│  │ • Uploader  │  │ • NumPy Array   │  │ • ImageNet Weights│   │
│  │ • Button    │  │ • Resize        │  │ • predict()       │   │
│  │ • Metric    │  │ • Normalize     │  │ • decode()        │   │
│  │ • Progress  │  │ • Preprocess    │  │                   │   │
│  └─────────────┘  └─────────────────┘  └───────────────────┘   │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Google Cloud Platform (Opsional)            │   │
│  │  • Service Account Authentication                        │   │
│  │  • Vision API (komputasi-awan-501315)                    │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## g) Rancangan Antarmuka (UI)

### Layout Halaman Utama

```
╔═══════════════════════════════════════════════════╗
║                                                   ║
║            ⚙️ SSIS Terminal                       ║
║    Smart Sparepart Identification System          ║
║  Engine: TensorFlow MobileNetV2 | Pure Image Rec  ║
║                                                   ║
║ ─────────────────────────────────────────────── ║
║                                                   ║
║  📂 Masukkan Visual Sparepart (JPG/PNG)           ║
║  ┌─────────────────────────────────────────────┐  ║
║  │         [Drag & Drop atau Browse]           │  ║
║  └─────────────────────────────────────────────┘  ║
║                                                   ║
║  ┌─────────────────────────────────────────────┐  ║
║  │                                             │  ║
║  │           [Preview Gambar]                  │  ║
║  │         Target Visual Terkunci              │  ║
║  │                                             │  ║
║  └─────────────────────────────────────────────┘  ║
║                                                   ║
║ ─────────────────────────────────────────────── ║
║                                                   ║
║  ┌─────────────────────────────────────────────┐  ║
║  │    🚀 Inisiasi Pemindaian Sparepart         │  ║
║  └─────────────────────────────────────────────┘  ║
║                                                   ║
╠═══════════════════════════════════════════════════╣
║                                                   ║
║  ✅ Sistem berhasil mengidentifikasi objek.       ║
║                                                   ║
║  🎯 Identifikasi Utama:                          ║
║  ┌─────────────────────────────────────────────┐  ║
║  │  KLASIFIKASI TERKUAT                        │  ║
║  │  ████  NAMA OBJEK  ████                     │  ║
║  │  ▲ Tingkat Kepercayaan: 85.32%              │  ║
║  └─────────────────────────────────────────────┘  ║
║                                                   ║
║  📊 Analisis Alternatif:                          ║
║  ┌─────────────────────────────────────────────┐  ║
║  │  Alternatif 1                               │  ║
║  │  ████████░░░░░░░░░░░  Akurasi: 8.45%       │  ║
║  │                                             │  ║
║  │  Alternatif 2                               │  ║
║  │  ███░░░░░░░░░░░░░░░░  Akurasi: 3.21%       │  ║
║  └─────────────────────────────────────────────┘  ║
║                                                   ║
╚═══════════════════════════════════════════════════╝
```

### Desain Visual

| Elemen UI             | Spesifikasi                                           |
|-----------------------|-------------------------------------------------------|
| **Layout**            | Centered (terpusat)                                   |
| **Warna Aksen**       | Cyan futuristik (`#00ADB5`)                           |
| **Font Metrik**       | 3.5rem, Bold (800)                                    |
| **Font Label**        | 1.2rem, Bold, UPPERCASE                               |
| **Warna Divider**     | Abu-abu gelap (`#333`)                                |
| **Icon Halaman**      | ⚙️ (gear)                                            |
| **Tema**              | Dark mode kompatibel                                  |

---

## h) Penjelasan Implementasi API/Framework pada Setiap Fitur

### 1. Implementasi Streamlit — Framework Antarmuka Web

**Konfigurasi Halaman:**
```python
st.set_page_config(page_title="SSIS | Neural Network", page_icon="⚙️", layout="centered")
```
- `st.set_page_config()` mengatur metadata halaman HTML termasuk judul tab browser, ikon, dan layout terpusat.

**Kustomisasi CSS:**
```python
st.markdown("""<style>...</style>""", unsafe_allow_html=True)
```
- Streamlit memungkinkan injeksi CSS kustom melalui `st.markdown()` dengan parameter `unsafe_allow_html=True` untuk mengubah tampilan default komponen.

**Komponen Interaktif:**
```python
uploaded_file = st.file_uploader("📂 Masukkan Visual Sparepart", type=["jpg", "jpeg", "png"])
st.button("🚀 Inisiasi Pemindaian Sparepart", type="primary", use_container_width=True)
```
- `st.file_uploader()` membuat komponen upload file dengan filter tipe file.
- `st.button()` membuat tombol interaktif dengan tipe "primary" (warna mencolok) dan lebar penuh.

**Komponen Output:**
```python
st.metric(label="KLASIFIKASI TERKUAT", value=top_label, delta=f"Tingkat Kepercayaan: {top_score:.2f}%")
st.progress(int(score), text=f"Akurasi: {score:.2f}%")
st.status("Menginisiasi sistem pengenalan citra...", expanded=True)
```
- `st.metric()` menampilkan data numerik dengan label, nilai utama, dan delta (perubahan).
- `st.progress()` menampilkan progress bar dengan teks kustom.
- `st.status()` menampilkan container status dengan animasi loading.

---

### 2. Implementasi TensorFlow/Keras — Model Deep Learning

**Memuat Model MobileNetV2:**
```python
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

@st.cache_resource
def load_model():
    return MobileNetV2(weights='imagenet')

model = load_model()
```
- `MobileNetV2(weights='imagenet')` memuat arsitektur MobileNetV2 beserta bobot yang telah dilatih pada dataset ImageNet (1.000 kelas).
- `@st.cache_resource` memastikan model hanya dimuat sekali dan di-cache di memori untuk menghindari pemuatan ulang saat halaman di-refresh.

**Pre-processing Gambar:**
```python
img = image.resize((224, 224))                    # Resize ke ukuran input model
img_array = np.array(img)                          # Konversi PIL Image ke NumPy array
if img_array.shape[-1] == 4:
    img_array = img_array[..., :3]                 # Buang channel alpha (RGBA → RGB)
img_array = np.expand_dims(img_array, axis=0)      # Tambah dimensi batch: (224,224,3) → (1,224,224,3)
img_array = preprocess_input(img_array)            # Normalisasi nilai piksel sesuai standar MobileNetV2
```
- Proses ini memastikan gambar input sesuai dengan format yang diharapkan oleh model MobileNetV2.

**Prediksi dan Decoding:**
```python
predictions = model.predict(img_array)                          # Menghasilkan array probabilitas 1.000 kelas
decoded_predictions = decode_predictions(predictions, top=3)[0] # Decode ke label yang dapat dibaca, ambil Top-3
```
- `model.predict()` menjalankan *forward pass* pada model dan menghasilkan probabilitas untuk setiap kelas.
- `decode_predictions()` memetakan indeks kelas ke label yang dapat dibaca manusia (misalnya: "motor_scooter", "power_drill").

---

### 3. Implementasi Pillow (PIL) — Pemrosesan Gambar

```python
from PIL import Image

image = Image.open(uploaded_file)    # Membuka file gambar yang diunggah
img = image.resize((224, 224))       # Mengubah ukuran gambar ke 224×224 piksel
```
- `Image.open()` membaca berbagai format gambar (JPG, PNG) dan menghasilkan objek PIL Image.
- `.resize()` mengubah dimensi gambar agar sesuai dengan input yang diperlukan model MobileNetV2.

---

### 4. Implementasi NumPy — Komputasi Numerik

```python
import numpy as np

img_array = np.array(img)                        # Konversi gambar ke array multidimensi
img_array = img_array[..., :3]                   # Slicing array untuk menghapus channel alpha
img_array = np.expand_dims(img_array, axis=0)    # Menambah dimensi batch
```
- NumPy digunakan untuk memanipulasi data gambar dalam bentuk array multidimensi yang diperlukan oleh TensorFlow.
- `np.expand_dims()` menambahkan dimensi batch karena model mengharapkan input berbentuk `(batch_size, height, width, channels)`.

---

### 5. Implementasi Google Cloud Platform — Infrastruktur Cloud

**Service Account Configuration:**
```json
{
  "type": "service_account",
  "project_id": "komputasi-awan-501315",
  "client_email": "vision-api-akses@komputasi-awan-501315.iam.gserviceaccount.com"
}
```
- File JSON service account menyimpan kredensial untuk autentikasi ke layanan Google Cloud.
- Project ID `komputasi-awan-501315` mengidentifikasi proyek GCP yang digunakan.
- Service account `vision-api-akses` memiliki izin untuk mengakses Google Cloud Vision API.
- Kredensial ini memungkinkan aplikasi untuk berkomunikasi dengan layanan cloud secara aman tanpa perlu login manual.

**Integrasi dengan Google Cloud Vision API:**
- Library `google-cloud-vision` telah terinstal dan siap digunakan untuk fitur pengenalan gambar berbasis cloud.
- Saat ini, aplikasi menggunakan model TensorFlow lokal (MobileNetV2) untuk klasifikasi, tetapi infrastruktur untuk integrasi dengan Vision API sudah tersedia sebagai opsi perluasan.

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan akademis mata kuliah **Komputasi Awan**.

---

## 👤 Kontak

Jika ada pertanyaan atau masalah, silakan hubungi pengembang melalui repository ini.
nah