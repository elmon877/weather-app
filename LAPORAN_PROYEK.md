# LAPORAN PROYEK KELOMPOK 6
## Pengembangan Aplikasi AI Weather (Langit): Klasifikasi 7 Cuaca, Deteksi Objek & Wajah, Chatbot Lokal Ollama, dan Penyimpanan PostgreSQL

---

## BAB I. KONSEP PROYEK

### 1.1 Latar Belakang
Pengenalan kondisi cuaca dari citra visual memiliki banyak manfaat praktis, mulai dari pemantauan lingkungan, edukasi meteorologi, hingga sistem pendukung keputusan berbasis gambar. Sebagian besar aplikasi klasifikasi cuaca sederhana hanya mengenali kelas dasar (seperti cerah, berawan, dan hujan) serta masih bergantung penuh pada layanan API cloud berbayar untuk fitur tanya-jawab cerdas.

Melalui proyek **AI Weather (Langit)**, Kelompok 6 mengembangkan aplikasi web berbasis kecerdasan buatan yang berjalan **secara lokal/offline** pada komponen AI intinya—meliputi klasifikasi **7 jenis cuaca** (termasuk **Badai**, **Hujan Es**, dan **Salju**), deteksi objek (**YOLOv8**), deteksi wajah (**dlib**), dan chatbot AI (**Ollama**)—serta menyimpan seluruh riwayat analisis dan percakapan ke dalam database **PostgreSQL**.

### 1.2 Tujuan Proyek
1. Membangun model *Deep Learning* berbasis **MobileNetV2** yang mampu mengenali **7 kelas cuaca**: *Cloudy* (Berawan), *Hail* (Hujan es), *Rain* (Hujan), *Shine* (Cerah), *Snow* (Salju), *Storm* (Badai), dan *Sunrise* (Matahari terbit).
2. Menerapkan sistem **validasi dan pemblokiran gambar di luar dataset** (*Out-of-Distribution detection*) agar foto non-cuaca tidak dipaksa masuk ke salah satu kelas cuaca.
3. Mengintegrasikan deteksi objek (**YOLOv8**) dan deteksi wajah (**dlib**) pada setiap foto yang dianalisis.
4. Menyediakan asisten tanya-jawab cuaca lokal/offline menggunakan **Ollama** (`llama3.2:1b`) yang juga dapat menerima unggahan foto langsung di kolom chat serta mengambil data cuaca *real-time* dari **Open-Meteo**.
5. Menyediakan kuis interaktif **"Tebak Cuaca"** berbasis gambar dari dataset latih serta penyimpanan riwayat analisis ke **PostgreSQL**.

### 1.3 Alur Kerja Sistem

```mermaid
flowchart LR
    U["Pengguna (Browser)"] -->|"Unggah Foto / Chat"| F["Flask Server (app.py)"]
    F -->|"1. Klasifikasi & Validasi OOD"| M["MobileNetV2 (model.pth + prototypes.pt)"]
    F -->|"2. Deteksi Objek"| Y["YOLOv8 (yolov8n.pt)"]
    F -->|"3. Deteksi Wajah"| D["dlib Frontal Face Detector"]
    F -->|"4. Tanya Jawab AI Lokal"| O["Ollama (127.0.0.1:11434 / llama3.2:1b)"]
    F -->|"5. Simpan & Muat Riwayat"| P["PostgreSQL (predictions & chat_logs)"]
    U -->|"Cuaca Real-Time"| OM["Open-Meteo API"]
```

---

## BAB II. TEKNOLOGI YANG DIGUNAKAN

| Komponen | Teknologi / Library | Peran dalam Sistem |
| :--- | :--- | :--- |
| **Bahasa & Web Server** | Python 3.13, Flask | Mengelola routing web, REST API (`/predict`, `/chat`, `/history`, `/quiz/next`, `/health`), dan penyajian *template* HTML. |
| **Klasifikasi Cuaca** | PyTorch, torchvision (MobileNetV2) | Melakukan *fine-tuning* dan inferensi citra ukuran `224 × 224` piksel ke 7 kelas cuaca. |
| **Validasi Dataset (OOD)** | PyTorch Cosine Similarity (`prototypes.pt`) | Menghitung kemiripan fitur gambar terhadap *centroid* 7 kelas dataset latih untuk memblokir foto di luar domain. |
| **Deteksi Objek** | Ultralytics YOLOv8 (`yolov8n.pt`) | Mendeteksi hingga 80 kelas objek COCO pada foto beserta koordinat *bounding box*. |
| **Deteksi Wajah** | dlib (`dlib-bin` 20.0.1) | Mendeteksi keberadaan dan jumlah wajah pada foto menggunakan *frontal face detector* (HOG + SVM). |
| **Chatbot AI Lokal** | Ollama (`llama3.2:1b`) | Menjalankan *Large Language Model* secara lokal/offline di `http://127.0.0.1:11434`. |
| **Database** | PostgreSQL 17 (`psycopg2-binary`) | Menyimpan riwayat prediksi foto (`predictions`) dan log percakapan (`chat_logs`). |
| **Data Cuaca Real-Time** | Open-Meteo API | Mengambil data suhu, kelembapan, kecepatan angin, dan prakiraan 5 hari tanpa API key. |
| **Antarmuka Web** | HTML5, CSS3, JavaScript, Canvas API | Menyajikan dashboard *dark/light glassmorphism* responsif dan menggambar *bounding box* di atas foto. |

### Dataset Pelatihan Model
Model dilatih menggunakan gabungan **Multi-class Weather Dataset** (4 kelas dasar) dan **Weather Dataset Kaggle** (*jehanbhathena/weather-dataset* untuk kelas tambahan) dengan total **2.025 foto** yang dibagi menjadi **70% data latih (1.419 foto)**, **15% validasi (303 foto)**, dan **15% uji (303 foto)**:

| Kelas (Dataset) | Label Indonesia | Jumlah Foto |
| :--- | :--- | :---: |
| `Cloudy` | Berawan | 300 |
| `Hail` | Hujan es | 300 |
| `Rain` | Hujan | 215 |
| `Shine` | Cerah | 253 |
| `Snow` | Salju | 300 |
| `Storm` | Badai | 300 |
| `Sunrise` | Matahari terbit | 357 |
| **Total** | **7 Kelas Cuaca** | **2.025** |

---

## BAB III. FITUR-FITUR YANG DIGUNAKAN

1. **Unggah Foto & Analisis AI (`POST /predict`)**
   - Pengguna dapat menyeret (*drag & drop*) atau memilih foto (JPG, PNG, WebP, maksimal 10 MB).
   - Sistem menampilkan prediksi cuaca utama, persentase keyakinan model, kemiripan dataset, grafik batang probabilitas 7 kelas, *bounding box* objek (YOLO, biru), jumlah wajah (dlib, merah), dan waktu analisis.
2. **Identifikasi & Pemblokiran Non-Dataset**
   - Menggunakan *feature centroid* di `prototypes.pt` (`SIM_THRESHOLD = 0.55`, `CONF_THRESHOLD = 0.50`) serta pengecekan wajah/objek indoor non-cuaca.
   - Foto yang sesuai dataset diterima (`HTTP 200`), sedangkan foto di luar dataset (misalnya foto ruangan, makanan, dokumen, atau potret acak) otomatis **diblokir (`HTTP 422`)** dan tidak disimpan ke database.
3. **Dashboard Cuaca Terkini**
   - Menampilkan suhu saat ini, kondisi cuaca, kelembapan, kecepatan angin, serta prakiraan 5 hari ke depan secara langsung dari Open-Meteo.
4. **Jenis Cuaca yang Dikenali**
   - Menampilkan 7 kartu kategori cuaca (*Berawan, Hujan, Cerah, Matahari Terbit, Badai, Hujan Es, Salju*) yang otomatis menyorot sesuai hasil prediksi.
5. **Kuis Interaktif "Tebak Cuaca" (`GET /quiz/next`)**
   - Mengambil gambar acak langsung dari 7 kelas dataset lokal dalam format 5 soal per ronde (`1/5` s.d. `5/5`).
   - Membandingkan jawaban pengguna dengan tebakan model MobileNetV2, lengkap dengan skor akhir dan **pembahasan jawaban**.
6. **Tanya Cuaca dengan AI (`POST /chat`) + Unggah Foto di Chat**
   - Menjawab pertanyaan cuaca secara offline menggunakan **Ollama** (`llama3.2:1b`), mengambil info cuaca kota terkini dari Open-Meteo, serta menyediakan tombol **`📎 Foto`** di kolom chat agar pengguna bisa mengunggah foto untuk dikenali oleh model dataset dan dijelaskan langsung oleh Ollama.
7. **Riwayat Analisis (`GET /history`) & Modal Detail**
   - Menampilkan riwayat analisis yang tersimpan di PostgreSQL lengkap dengan *thumbnail* gambar (`static/thumbs/<id>.jpg`), label, persentase keyakinan, jumlah objek/wajah, waktu, serta tombol **`Detail →`** untuk melihat rincian seluruh skor 7 kelas.
8. **Mode Gelap & Terang + Desain Responsif**
   - Mendukung pergantian tema *Dark/Light Mode* dengan transisi halus tanpa mengubah tata letak komponen, serta otomatis tersusun vertikal 1 kolom pada layar perangkat mobile.

---

## BAB IV. CARA KERJA OLLAMA (CHATBOT AI LOKAL)

### 4.1 Arsitektur Lokal Ollama
**Ollama** berfungsi sebagai *runtime* dan server API lokal untuk menjalankan *Large Language Model* (`llama3.2:1b`) langsung di perangkat pengguna tanpa bergantung pada API internet.
- **Alamat Server Lokal**: `http://127.0.0.1:11434`
- **Lokasi Penyimpanan Model**: `D:\ollama-models` (diatur melalui *environment variable* `OLLAMA_MODELS` agar tidak membebani drive `C:`).
- Karena model sudah diunduh ke penyimpanan lokal (`ollama pull llama3.2:1b`), seluruh proses inferensi teks berlangsung **100% offline**.

### 4.2 Alur Kerja Integrasi Ollama di Aplikasi

```mermaid
sequenceDiagram
    participant Browser as Browser (index.html)
    participant Flask as Backend Flask (/chat)
    participant Ollama as Ollama Lokal (127.0.0.1:11434)
    participant DB as PostgreSQL (chat_logs)

    Browser->>Browser: Cek intent cuaca real-time (Open-Meteo)
    Browser->>Flask: POST /chat (message, history, weather_context)
    Flask->>Ollama: GET /api/tags (deteksi model aktif)
    Ollama-->>Flask: Daftar model (mis. llama3.2:1b)
    Flask->>Ollama: POST /api/chat (system_prompt + history + message)
    Ollama-->>Flask: Balasan teks dari LLM lokal
    Flask->>DB: INSERT INTO chat_logs
    Flask-->>Browser: JSON {reply, model, source: "ollama"}
```

### 4.3 Penjelasan Tahapan
1. **Penyaringan Intent di Frontend**: Saat pengguna mengirim pesan, JavaScript memeriksa apakah pertanyaan menanyakan cuaca kota saat ini/besok (misalnya *"cuaca di Medan hari ini"*). Jika ya, data diambil langsung dari Open-Meteo dan disimpan ke `weather_context`.
2. **Pengiriman ke Endpoint `/chat`**: Pertanyaan umum, diskusi fenomena cuaca, atau pertanyaan tentang foto yang baru diunggah dikirim ke `POST /chat` di `app.py` bersama maksimal 6 riwayat pesan terakhir dan `weather_context`.
3. **Auto-Deteksi Model (`resolve_ollama_model`)**: Backend memanggil `GET /api/tags` ke Ollama lokal untuk mendeteksi model yang terpasang (secara otomatis memilih `llama3.2:1b` jika `OLLAMA_MODEL` tidak diset secara manual).
4. **Pembentukan Prompt & Inferensi**: Backend menyusun *system prompt* berbahasa Indonesia yang menjelaskan peran asisten aplikasi **Langit** dan ke-7 kelas cuaca yang dikenali, lalu memanggil `POST /api/chat` dengan `stream: False`.
5. **Pencatatan & Mekanisme Fallback**:
   - Jika berhasil, jawaban ditampilkan di UI dengan efek chat profesional dan disimpan ke tabel `chat_logs` di PostgreSQL.
   - Jika server Ollama sedang tidak aktif (`HTTP 503`), aplikasi tetap berjalan normal dengan mekanisme *fallback* ke daftar tanya-jawab statis (*rule-based QA*).

---

## BAB V. HASIL PENGUJIAN DAN PENUTUP

### 5.1 Hasil Pengujian
1. **Pelatihan Model 7 Kelas (`train.py --epochs 5`)**:
   - Data latih: 1.419 gambar | Validasi: 303 gambar | Uji: 303 gambar.
   - Epoch 5/5 mencapai *train accuracy* **98,0%**, *validation accuracy* **95,7%**, dan **akurasi data uji (test accuracy) sebesar 96,7%**.
2. **Pengujian Validasi Dataset & Pemblokiran (`/predict`)**:
   - Foto sampel dari dataset (`Cloudy`, `Storm`, `Hail`, `Sunrise`) diterima (`HTTP 200`) dengan kemiripan dataset `80%–97%`.
   - Gambar acak di luar dataset ditolak otomatis (`HTTP 422`, `rejected: True`) dengan kemiripan `29,6%`.
3. **Pengujian Endpoint & Integrasi**:
   - `GET /`, `GET /health`, `GET /quiz/next`, `GET /history`, dan `POST /chat` berjalan sesuai rancangan, baik saat Ollama & PostgreSQL aktif maupun saat kondisi *fallback*.

### 5.2 Kesimpulan
Aplikasi **AI Weather (Langit)** berhasil mengintegrasikan model klasifikasi 7 jenis cuaca (**MobileNetV2**, akurasi uji 96,7%) dengan validasi pemblokiran foto di luar dataset, deteksi objek (**YOLOv8**), deteksi wajah (**dlib**), chatbot AI lokal/offline (**Ollama `llama3.2:1b`**), serta pencatatan riwayat ke **PostgreSQL** dalam satu antarmuka web modern dan responsif.
