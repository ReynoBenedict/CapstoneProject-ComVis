# Sistem Verifikasi Kuantitas Part dalam Kemasan Tertutup Menggunakan Computer Vision

> Capstone Project LK-3 - Quality Control Packaging berbasis YOLOv8

---

## Deskripsi Proyek

Repository ini berisi implementasi modul Computer Vision untuk sistem verifikasi jumlah part pada proses packaging quality control. Sistem dikembangkan menggunakan pendekatan Deep Learning berbasis YOLOv8 untuk mendeteksi dan menghitung komponen secara otomatis dari citra.

Implementasi pada repository ini berfokus pada:

- Pelatihan model Computer Vision
- Pengolahan dan konfigurasi dataset
- Evaluasi hasil training
- Inference atau prediksi object pada gambar
- Penyimpanan hasil deteksi dan visualisasi model

Project ini merupakan bagian dari Capstone Project LK-3 dan dikembangkan menggunakan pendekatan lightweight agar tetap dapat dijalankan pada perangkat lokal dengan resource terbatas.

---

## Status Implementasi Saat Ini

**Fitur yang sudah berhasil diimplementasikan:**

- Dataset berhasil dikonfigurasi dan dibaca model
- Training model YOLOv8 berhasil dijalankan
- Model berhasil menghasilkan file `best.pt`
- Inference/prediction pada gambar berhasil dilakukan
- Sistem berhasil mendeteksi dan menghitung object
- Hasil prediction berhasil disimpan dalam bentuk image output
- Evaluasi dasar model berhasil diperoleh melalui training metrics

**Fitur yang belum sepenuhnya diimplementasikan:**

- Evaluasi lanjutan melalui `evaluate.py`
- Real-time webcam detection pada `test_camera.py`
- Optimisasi training menggunakan GPU CUDA
- Integrasi backend/API
- Multi-object verification

Bagian tersebut masih berada dalam tahap pengembangan lanjutan dan belum menjadi fokus utama implementasi LK-3 saat ini.

---

## Tujuan

- Mendeteksi part secara otomatis dari citra
- Menghitung jumlah part dalam satu gambar
- Membantu proses quality control packaging
- Mengurangi human error pada proses inspeksi
- Menyediakan proof-of-concept sistem inspeksi berbasis AI

---

## Teknologi yang Digunakan

| Komponen | Detail |
|---|---|
| Language | Python |
| Framework | Ultralytics YOLOv8 |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Data Processing | NumPy, Pandas, Matplotlib |
| Model | `yolov8n` |

### Alasan Pemilihan Model

Model `yolov8n` dipilih karena:

- Lightweight dan stabil
- Cocok untuk resource lokal terbatas
- Inference relatif cepat
- Konsumsi resource lebih rendah
- Sesuai untuk kebutuhan proof-of-concept akademik

---

## Dataset

Dataset menggunakan format export dari Roboflow dengan struktur YOLO format.

```text
dataset4/
├── train/
│   ├── images/
│   └── labels/
└── data.yaml
```

| Info | Detail |
|---|---|
| Total gambar | ±1733 image |
| Class | `spur gear` |
| Format anotasi | YOLO annotation |

### Catatan Dataset

Dataset saat ini masih memiliki keterbatasan pada pemisahan data validasi dan testing. Sebagian proses evaluasi masih menggunakan konfigurasi sederhana menyesuaikan kondisi dataset yang tersedia.

---

## Struktur Project

```text
Capstone/
├── dataset4/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml
│
├── prediction_outputs/
├── runs/
│
├── train.py
├── predict.py
├── evaluate.py
├── test_camera.py
│
├── requirements.txt
└── README.md
```

---

## Hasil Training dan Evaluasi Sementara

| Metric | Hasil |
|---|---|
| Precision | ±0.98 |
| Recall | ±0.98 |
| mAP@50 | ±0.98 |
| mAP@50-95 | ±0.83 |

Berdasarkan hasil training awal, model menunjukkan performa yang cukup baik untuk kebutuhan proof-of-concept pada proses quality control packaging.

### Environment dan Resource

Training saat ini masih dijalankan menggunakan CPU dan belum menggunakan akselerasi GPU CUDA secara penuh karena proses konfigurasi environment masih dalam tahap penyesuaian.

Spesifikasi perangkat yang digunakan:

| Komponen | Detail |
|---|---|
| Device | ASUS TUF Gaming F15 |
| GPU | NVIDIA RTX 3050 Laptop GPU 4GB |
| Training saat ini | CPU |
| OS | Windows |

---

## Cara Menjalankan Project

### 1. Install Dependency

Disarankan menggunakan virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependency:

```bash
pip install -r requirements.txt
```

### 2. Training Model

```bash
python train.py
```

Output training akan tersimpan pada folder:

```text
runs/
```

### 3. Prediksi / Inference

```bash
python predict.py
```

Hasil prediction akan tersimpan pada folder:

```text
prediction_outputs/
```

---

## Output Training

Folder output training berisi:

```text
runs/
├── weights/
│   ├── best.pt
│   └── last.pt
├── results.png
├── results.csv
└── confusion_matrix.png
```

---

## Kendala Pengembangan

Beberapa kendala yang ditemukan selama implementasi:

- Konfigurasi CUDA environment pada perangkat lokal
- Kompatibilitas dependency Python dan PyTorch
- Keterbatasan VRAM GPU
- Ukuran dataset yang cukup besar untuk local training
- Keterbatasan waktu implementasi

Namun pipeline utama seperti training, inference, dan evaluasi dasar berhasil dijalankan dengan baik.

---

## Rencana Pengembangan Selanjutnya

Pengembangan berikutnya direncanakan mencakup:

- Optimisasi training menggunakan GPU CUDA
- Evaluasi model yang lebih komprehensif
- Implementasi real-time webcam detection
- Integrasi backend/API
- Dukungan multi-object verification
- Pengembangan dataset dengan variasi kondisi yang lebih kompleks
