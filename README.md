# SanGeo — Peta Isu Lingkungan ID

Dashboard web interaktif berbasis **Flask** dan **Natural Language Processing (NLP)** untuk memetakan, mengklasifikasikan, dan menganalisis pemberitaan isu lingkungan di Indonesia ke dalam **5 kategori isu** serta **38 provinsi**.

---

## 1. Project Description

### Latar Belakang
Pemberitaan media daring mengenai isu lingkungan di Indonesia (seperti pencemaran lingkungan, sampah dan limbah, perubahan iklim, kerusakan hutan, hingga konservasi alam) terus meningkat dengan volume data yang sangat besar. Membaca dan mengelompokkan ribuan artikel secara manual untuk memahami tren, tingkat urgensi, serta wilayah terdampak membutuhkan waktu dan tenaga yang besar.

### Tujuan Pengembangan
**SanGeo — Peta Isu Lingkungan ID** dikembangkan untuk:
1. Mengklasifikasikan berita lingkungan Indonesia secara otomatis ke dalam **5 kategori utama** (*Pencemaran Lingkungan*, *Sampah dan Limbah*, *Perubahan Iklim*, *Kerusakan Hutan*, dan *Konservasi Alam*).
2. Membandingkan kinerja arsitektur deep learning ringan (**BiLSTM**) dengan model transformer bahasa Indonesia (**IndoBERT**) pada tugas klasifikasi teks berita.
3. Menyajikan hasil analisis dalam dashboard interaktif yang mudah dipahami pengguna: ringkasan statistik & tren tahunan, peta 3D sebaran & indeks keparahan 38 provinsi, heatmap fokus media, penjelajah berita dengan ekstraksi entitas (**NER**), serta fitur uji klasifikasi teks baru secara langsung.

---

## 2. Installation Steps

### Prasyarat
- **Python 3.9+**
- **pip** (Python package manager)
- *(Opsional)* GPU dengan CUDA untuk inferensi lebih cepat

### Langkah Instalasi & Menjalankan Aplikasi

1. **Clone repositori**
   ```bash
   git clone https://github.com/SansanWirsan/ML-UAP-Wirsan-193.git
   cd ML-UAP-Wirsan-193
   ```

2. **Buat dan aktifkan virtual environment**
   ```bash
   python -m venv venv

   # Windows (PowerShell):
   .\venv\Scripts\Activate.ps1

   # Linux / macOS:
   source venv/bin/activate
   ```

3. **Install seluruh dependensi**
   ```bash
   pip install -r flask_isu/requirements.txt
   ```

4. **Siapkan file dataset dan bobot model**
   Karena beberapa file berukuran besar (>100 MB, melebihi batas unggahan standar GitHub), unduh file berikut melalui Google Drive lalu letakkan di dalam folder `flask_isu/data/`:

   | File | Ukuran | Link Unduh |
   | :--- | :---: | :--- |
   | `berita_berlabel.csv` | ~152 MB | [Download dari Google Drive](https://drive.google.com/file/d/1S-qzRUl2EVtvKb4tZqo2Q-bTINts5S7Q/view?usp=sharing) |
   | `IndoBERT.pt` | ~475 MB | [Download dari Google Drive](https://drive.google.com/file/d/1OPn4GYQJfIb-VoroIyg-iT1WkVbxf9xu/view?usp=drive_link) |
   | `BiLSTM.pt` | ~20.5 MB | [Download dari Google Drive](https://drive.google.com/file/d/1GV9av729_OyaR7-kRv7_cWCPl6yPEqVI/view?usp=drive_link) |
   | `tanggal.csv` *(opsional)* | ~7.5 MB | Pemetaan tanggal terbit berita |

   > **Catatan:** File `provinsi.geojson` sudah disertakan di repositori, dan cache `dashboard_tambahan.csv` akan dibuat otomatis saat aplikasi pertama kali dijalankan.

5. **Jalankan server web Flask**
   ```bash
   python flask_isu/app.py
   ```

6. **Akses aplikasi di browser**
   ```text
   http://127.0.0.1:5000
   ```

> **Info Startup:** Pesan `classifier.weight | MISSING` dari `transformers` saat server pertama kali dijalankan adalah hal **normal**, karena lapisan klasifikasi pada model dasar `indobenchmark/indobert-base-p1` langsung ditimpa oleh bobot hasil *fine-tuning* di `IndoBERT.pt` pada baris berikutnya di `flask_isu/model.py`.

---

## 3. Model Description

Proyek ini menggunakan **dua model klasifikasi teks** untuk memetakan berita ke 5 kategori isu lingkungan, ditambah **satu model NER** untuk ekstraksi informasi aktor/instansi pada halaman detail berita.

### a. Bidirectional LSTM (BiLSTM)
- **Arsitektur** (`flask_isu/model.py`):
  - `Embedding(vocab_size + 2, 128, padding_idx=0)` dengan ukuran kosakata hingga **40.000 token** dari data latih.
  - `LSTM(128, 128, batch_first=True, bidirectional=True)` (total representasi `256` dimensi).
  - *Masked Global Max Pooling* untuk mengekstrak fitur paling menonjol dari seluruh token.
  - `Dropout(0.4)` diikuti `Linear(256, 5)` + aktivasi `Softmax`.
- **Panjang input maksimum**: `300` kata.
- **Kelebihan**: Sangat cepat dilatih (**1.8 menit**), ukuran model kecil (**~20.5 MB**), dan ringan saat inferensi.

### b. IndoBERT (`indobenchmark/indobert-base-p1`)
- **Arsitektur**: Model transformer pra-latih khusus bahasa Indonesia dengan kepala klasifikasi 5 kelas (`AutoModelForSequenceClassification`, `num_labels=5`).
- **Panjang input maksimum**: `192` token.
- **Kelebihan**: Mampu menangkap konteks semantik dan hubungan antarkata yang kompleks dalam berita berbahasa Indonesia dengan akurasi & keseimbangan antar-kelas lebih tinggi.
- **Kekurangan**: Waktu pelatihan jauh lebih lama (**24.7 menit**) dan ukuran checkpoint lebih besar (**~475 MB**).

### c. Pra-pemrosesan & Pencegahan Kebocoran Kata Kunci
- Sebelum masuk ke kedua model, teks berita dibersihkan dengan menghapus kata kunci pelabelan otomatis (`KATA` / regex `SEMUA` di `model.py`) agar model belajar dari **konteks kalimat**, bukan sekadar menghafal kata kunci pembentuk label.
- Pembagian data menggunakan *stratified split*: **70% Train**, **15% Validation**, **15% Test** (`random_state=42`).

### d. Named Entity Recognition (NER) — Ekstraksi Detail Berita
- Menggunakan `cahya/bert-base-indonesian-NER` (dimuat secara *lazy-load* saat pengguna mengklik baris berita di halaman `/jelajah`) untuk mendeteksi entitas aktor/instansi (`ORG`, `NOR`, `PER`), dikombinasikan dengan ekstraksi angka dampak dan perkiraan tanggal kejadian berbasis regex.

---

## 4. Results and Analysis

Evaluasi dilakukan pada **9.052 sampel data uji** menggunakan metrik *Accuracy*, *Precision*, *Recall*, dan *F1 Macro* terhadap label otomatis:

| Model | Accuracy | Precision | Recall | F1 Macro | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BiLSTM** | 91.23% | 89.59% | 89.50% | 89.52% | **1.8 menit** |
| **IndoBERT** | **93.50%** | **91.98%** | **92.60%** | **92.28%** | 24.7 menit |

### Confusion Matrix

| BiLSTM | IndoBERT |
| :---: | :---: |
| ![Confusion Matrix BiLSTM](flask_isu/data/cm_BiLSTM.png) | ![Confusion Matrix IndoBERT](flask_isu/data/cm_IndoBERT.png) |

### Analisis Performa
1. **Keunggulan IndoBERT**: IndoBERT mengungguli BiLSTM pada seluruh metrik evaluasi, dengan peningkatan **+2.27%** pada *Accuracy* (`93.50%` vs `91.23%`) dan **+2.76%** pada *F1 Macro* (`92.28%` vs `89.52%`).
2. **Pengurangan Kesalahan Antar-Kategori**: Dari confusion matrix terlihat IndoBERT lebih baik dalam membedakan kategori yang sering beririsan secara konteks, terutama:
   - *Pencemaran Lingkungan* tepat terprediksi naik dari **1.089 → 1.155** (salah diklasifikasi ke *Sampah & Limbah* turun drastis dari **95 → 50**).
   - *Konservasi Alam* tepat terprediksi naik dari **1.612 → 1.691** (salah diklasifikasi ke *Kerusakan Hutan* turun dari **96 → 50**).
   - *Perubahan Iklim* tepat terprediksi naik dari **666 → 701**.
3. **Trade-off Kecepatan vs Akurasi**: BiLSTM melatih **~13.5× lebih cepat** dibanding IndoBERT (`1.8` vs `24.7` menit) dan tetap mencapai F1 Macro hampir 90%, sehingga cocok untuk skenario komputasi terbatas. Namun, untuk akurasi produksi terbaik, **IndoBERT** dipilih sebagai model utama rujukan.
4. **Keterbatasan**: Metrik di atas dihitung terhadap **label otomatis berbasis kata kunci**, bukan anotasi manual manusia. Selain itu, karena klasifikasi memakai `softmax` 5 kelas tetap, input di luar topik lingkungan tetap dipetakan ke 5 kelas tersebut; pada antarmuka (`/model`) ditambahkan informasi otomatis jika probabilitas tertinggi `< 50%` atau jika prediksi BiLSTM dan IndoBERT saling berbeda.

---

## 5. Live Demo Link

> **Live Demo:** `[TAMBAHKAN_LINK_DEPLOY_DI_SINI]` *(contoh: `https://sangeo-isu-lingkungan.onrender.com` atau URL Hugging Face Spaces / Railway / VPS)*

*(Sementara belum di-deploy, aplikasi dapat dijalankan secara lokal mengikuti langkah pada bagian **2. Installation Steps**.)*

---

## Fitur Dashboard & Struktur Proyek

| Rute | Halaman | Fungsi Utama |
| :--- | :--- | :--- |
| `/` | **Ringkasan** | KPI animasi, tren tahunan (Chart.js), kartu peta mini Indonesia, gauge cakupan lokasi (SVG), donut kategori, dan grafik urgensi. |
| `/peta` | **Pemetaan Isu** | Peta 3D SVG 38 provinsi, 6 kartu sorotan per pulau besar, filter otomatis (default: *Indeks keparahan*), tabel Top 10 provinsi, dan heatmap 15 media teratas (*rounded tiles*). |
| `/jelajah` | **Jelajah Berita** | Filter otomatis multi-kriteria, pencarian kata kunci, panel detail berita otomatis (ringkasan, lokasi, aktor NER, angka dampak), serta ekspor CSV (`/unduh`). |
| `/model` | **Model & Uji** | Uji klasifikasi teks berita baru (5 tombol contoh label + indikator keyakinan), serta bagian terpisah *Hasil Eksperimen & Konfigurasi Model* (tabel metrik, grafik Akurasi vs F1, dan confusion matrix interaktif). |

```text
├── .gitignore
├── README.md
└── flask_isu/
    ├── app.py                  # Routing Flask, visualisasi, & data template
    ├── core.py                 # Pemrosesan teks, deteksi provinsi, urgensi, & NER
    ├── model.py                # Loader & inferensi model BiLSTM dan IndoBERT
    ├── tambahan.py             # Ekstraksi nama media, tanggal terbit, & tanggal kejadian
    ├── requirements.txt        # Daftar dependensi Python
    ├── static/style.css        # Design system, peta 3D, animasi, & responsif
    ├── templates/              # Template HTML (base, ringkasan, peta, jelajah, model)
    └── data/                   # Dataset, bobot model (.pt), GeoJSON, & confusion matrix PNG
```

---

## Lisensi & Kredit

Proyek Praktikum **Machine Learning — Semester 7**.
Data poligon batas 38 provinsi Indonesia berasal dari `denyherianto/indonesia-geojson-topojson-maps-with-38-provinces`.
