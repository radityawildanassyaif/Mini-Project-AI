# =================================================================
# utils/preprocessing.py
# -----------------------------------------------------------------
# File ini berisi fungsi-fungsi bantuan (helper) untuk mengubah
# data kategorikal (teks) menjadi data numerik (angka), karena
# algoritma Machine Learning hanya bisa memproses angka.
#
# Dipakai oleh:
#   - train_model.py  -> saat melatih model (encoding dataset)
#   - app.py           -> saat memproses input dari form website
# =================================================================

from sklearn.preprocessing import LabelEncoder


# Daftar kolom kategorikal (berisi teks) yang ada di dataset heart.csv
KOLOM_KATEGORIKAL = [
    "Sex",            # Jenis kelamin: M / F
    "ChestPainType",  # Jenis nyeri dada: ATA, NAP, ASY, TA
    "RestingECG",     # Hasil EKG saat istirahat: Normal, ST, LVH
    "ExerciseAngina", # Nyeri dada saat olahraga: Y / N
    "ST_Slope",       # Kemiringan segmen ST: Up, Flat, Down
]


def buat_label_encoders(df):
    """
    Membuat satu LabelEncoder untuk setiap kolom kategorikal,
    lalu langsung menerapkannya (fit_transform) ke DataFrame.

    LabelEncoder bekerja dengan mengubah setiap nilai teks unik
    menjadi angka, contoh:
        Sex: ['M', 'F']  ->  [1, 0]
        ChestPainType: ['ATA', 'NAP', 'ASY', 'TA']  ->  [1, 2, 0, 3]

    Parameter:
        df (DataFrame): dataset yang masih berisi kolom teks

    Return:
        df (DataFrame): dataset yang sudah diubah jadi angka
        encoders (dict): kumpulan LabelEncoder per kolom, disimpan
                          agar bisa dipakai ulang saat prediksi di app.py
    """
    encoders = {}

    for kolom in KOLOM_KATEGORIKAL:
        le = LabelEncoder()
        df[kolom] = le.fit_transform(df[kolom])
        encoders[kolom] = le  # simpan encoder-nya, bukan cuma hasilnya

    return df, encoders


def encode_input_form(data_form: dict, encoders: dict) -> dict:
    """
    Mengubah data yang dikirim dari form website (masih berupa teks
    untuk kolom kategorikal) menjadi angka, menggunakan encoder yang
    SAMA PERSIS dengan yang dipakai saat training (encoders.pkl).

    Ini penting: encoder saat prediksi harus konsisten dengan encoder
    saat training, supaya angka yang dihasilkan punya arti yang sama.

    Parameter:
        data_form (dict): data mentah dari form, contoh:
            {"Sex": "M", "ChestPainType": "ATA", ...}
        encoders (dict): kumpulan LabelEncoder hasil training

    Return:
        dict: data yang kolom kategorikalnya sudah jadi angka
    """
    hasil = dict(data_form)  # copy supaya data asli tidak berubah

    for kolom in KOLOM_KATEGORIKAL:
        le = encoders[kolom]
        nilai_asli = hasil[kolom]
        # transform() mengubah teks menjadi angka sesuai mapping saat training
        hasil[kolom] = int(le.transform([nilai_asli])[0])

    return hasil
