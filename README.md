# Heart Disease AI — Klasifikasi Risiko Penyakit Jantung

Mini project: **"Penerapan Artificial Intelligence untuk Klasifikasi Risiko
Penyakit Jantung Menggunakan Algoritma Decision Tree"**

AI pada project ini **dibuat sendiri menggunakan Machine Learning**
(`DecisionTreeClassifier` dari scikit-learn) — **tidak menggunakan API AI
apa pun** (bukan Gemini, ChatGPT, atau layanan sejenis).

---

## 1. Struktur Project

```
Heart-Disease-AI/
│
├── app.py                  # Server Flask: memuat model & melayani prediksi
├── train_model.py          # Script untuk melatih & menyimpan model
├── requirements.txt        # Daftar library Python yang dibutuhkan
├── model.pkl                # (dihasilkan otomatis setelah training)
├── label_encoder.pkl        # (dihasilkan otomatis setelah training)
├── decision_tree.png        # (dihasilkan otomatis: visualisasi pohon)
│
├── dataset/
│     └── heart.csv          # Dataset Heart Failure Prediction (kamu download dari Kaggle)
│
├── templates/
│     └── index.html         # Halaman utama website (form input)
│
├── static/
│     ├── style.css           # Styling tampilan
│     └── script.js            # Logika frontend (fetch ke backend, render hasil)
│
└── utils/
      └── preprocessing.py     # Fungsi bantu encoding data kategorikal
```

---

## 2. Dataset

Download dataset **"Heart Failure Prediction Dataset"** dari Kaggle:
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

Setelah didownload, **letakkan file `heart.csv` di dalam folder `dataset/`**,
sehingga path-nya menjadi: `dataset/heart.csv`

Kolom-kolom pada dataset ini:

| Kolom            | Keterangan                                          |
|-------------------|-----------------------------------------------------|
| Age               | Umur pasien                                          |
| Sex               | Jenis kelamin (M/F)                                   |
| ChestPainType     | Jenis nyeri dada (TA, ATA, NAP, ASY)                   |
| RestingBP         | Tekanan darah saat istirahat (mm Hg)                   |
| Cholesterol       | Kadar kolesterol (mg/dl)                                |
| FastingBS         | Gula darah puasa > 120 mg/dl (1 = ya, 0 = tidak)         |
| RestingECG        | Hasil EKG saat istirahat (Normal, ST, LVH)                |
| MaxHR             | Detak jantung maksimum yang tercapai                       |
| ExerciseAngina    | Nyeri dada saat olahraga (Y/N)                               |
| Oldpeak           | Depresi segmen ST akibat olahraga                              |
| ST_Slope          | Kemiringan segmen ST puncak olahraga (Up, Flat, Down)            |
| **HeartDisease**  | **Target**: 0 = tidak berisiko, 1 = berisiko (kolom yang diprediksi) |

---

## 3. Cara Instalasi

> Pastikan Python 3.9+ sudah terpasang.

1. **Buka folder project di Visual Studio Code.**

2. **(Opsional, disarankan) Buat virtual environment:**
   ```bash
   python -m venv venv
   ```
   Aktifkan:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

3. **Install semua library:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Pastikan `dataset/heart.csv` sudah ada** (lihat bagian Dataset di atas).

---

## 4. Cara Menjalankan

### Langkah 1 — Latih model (wajib dilakukan sekali di awal)

```bash
python train_model.py
```

Script ini akan:
- Membaca dan menampilkan informasi dataset
- Mengecek missing value
- Melakukan preprocessing (label encoding)
- Membagi data training (80%) dan testing (20%)
- Melatih `DecisionTreeClassifier`
- Menampilkan **Accuracy**, **Confusion Matrix**, dan **Classification Report**
- Menyimpan visualisasi pohon keputusan ke `decision_tree.png`
- Menyimpan model ke `model.pkl` dan encoder ke `label_encoder.pkl`

### Langkah 2 — Jalankan website

```bash
python app.py
```

Buka browser dan akses:
```
http://127.0.0.1:5000
```

⚠️ **Penting**: `app.py` hanya bisa berjalan dengan benar setelah
`train_model.py` selesai dijalankan minimal satu kali (karena `app.py`
membutuhkan `model.pkl` dan `label_encoder.pkl`).

---

## 5. Penjelasan Setiap File

### `train_model.py`
Script yang dijalankan **manual sekali** lewat terminal untuk melatih
model. Alurnya: baca dataset → cek missing value → encoding kategorikal →
split data 80:20 → training `DecisionTreeClassifier` → evaluasi (accuracy,
confusion matrix, classification report) → visualisasi pohon → simpan
`model.pkl` & `label_encoder.pkl` menggunakan `joblib`.

### `utils/preprocessing.py`
Berisi fungsi `buat_label_encoders()` (dipakai saat training, mengubah
kolom teks menjadi angka) dan `encode_input_form()` (dipakai saat
prediksi di `app.py`, mengubah input form menjadi angka dengan encoder
yang sama persis seperti saat training, supaya hasilnya konsisten).

### `app.py`
Server Flask dengan 2 route:
- `GET /` → menampilkan `index.html` (form input).
- `POST /predict` → menerima data form (JSON), mengubah tipe data,
  melakukan encoding, menyusun ke `DataFrame` dengan urutan kolom yang
  sama seperti saat training, lalu memanggil `model.predict()` dan
  `model.predict_proba()` untuk mendapatkan hasil dan probabilitasnya.

### `templates/index.html`
Halaman dengan form berisi 11 input data kesehatan, tombol **PREDIKSI**,
serta area untuk menampilkan loading, error, dan hasil prediksi.

### `static/style.css`
Styling modern & responsif: skema warna biru gelap, hijau untuk hasil
aman, merah untuk hasil berisiko, beserta progress bar probabilitas.

### `static/script.js`
Menangkap submit form → mengirim data ke `/predict` lewat `fetch()` →
menampilkan loading → merender hasil (status, ikon, warna kartu, dan
bar probabilitas) atau pesan error jika gagal.

---

## 6. Alur Sistem Singkat

1. **(Sekali di awal)** `train_model.py` dijalankan untuk melatih model
   dan menyimpannya sebagai `model.pkl`.
2. Pengguna membuka website dan mengisi form data kesehatan.
3. `script.js` mengirim data ke `app.py` melalui endpoint `/predict`.
4. `app.py` memvalidasi & meng-encode data, lalu memuat `model.pkl`
   untuk melakukan prediksi.
5. Model `DecisionTreeClassifier` mengembalikan label (0/1) beserta
   probabilitasnya.
6. Hasil dikirim kembali ke frontend dan ditampilkan dengan warna serta
   ikon sesuai status (✅ aman / ⚠️ berisiko).

---

## 7. Catatan untuk Presentasi

- Sebutkan bahwa AI **dibangun dari nol menggunakan algoritma Decision
  Tree** (bukan memanggil API AI eksternal) — ini sesuai requirement
  tugas.
- Tunjukkan `decision_tree.png` saat presentasi untuk menjelaskan cara
  kerja pohon keputusan secara visual.
- Jelaskan juga **Confusion Matrix** dan **Classification Report** dari
  hasil `train_model.py`, bukan hanya angka accuracy saja — ini
  menunjukkan pemahaman yang lebih dalam soal evaluasi model.
- Hasil prediksi di website ini bersifat edukasi, bukan diagnosis medis
  sungguhan (sudah dicantumkan disclaimer-nya di halaman hasil).
