import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from utils.preprocessing import buat_label_encoders, KOLOM_KATEGORIKAL


print("=" * 60)
print("STEP 1: Membaca dataset")
print("=" * 60)

# Pastikan file heart.csv sudah diletakkan di folder dataset/
# Dataset: "Heart Failure Prediction Dataset" (Kaggle - fedesoriano)
df = pd.read_csv("dataset/heart.csv")

print(f"Jumlah baris  : {df.shape[0]}")
print(f"Jumlah kolom  : {df.shape[1]}")
print("\nKolom dataset:")
print(df.columns.tolist())
print("\n5 data teratas:")
print(df.head())


print("\n" + "=" * 60)
print("STEP 2: Informasi dataset")
print("=" * 60)
print(df.info())

print("\nJumlah pasien Tidak Berisiko (0) vs Berisiko (1):")
print(df["HeartDisease"].value_counts())


print("\n" + "=" * 60)
print("STEP 3: Mengecek missing value")
print("=" * 60)
jumlah_missing = df.isnull().sum()
print(jumlah_missing)

if jumlah_missing.sum() == 0:
    print("\nTidak ada missing value pada dataset. Lanjut ke preprocessing.")
else:
    # Jika ternyata ada missing value, baris tersebut dihapus
    # (untuk dataset heart.csv versi Kaggle ini biasanya sudah bersih)
    df = df.dropna()
    print("\nMissing value ditemukan dan baris terkait sudah dihapus.")


print("\n" + "=" * 60)
print("STEP 4: Preprocessing data (Label Encoding)")
print("=" * 60)

# Kolom kategorikal (berisi teks) diubah menjadi angka menggunakan
# LabelEncoder, contoh: Sex ['M', 'F'] -> [1, 0]
# Fungsi ini ada di utils/preprocessing.py supaya bisa dipakai ulang
# di app.py dengan encoder yang konsisten.
df, label_encoders = buat_label_encoders(df)

print("Kolom kategorikal yang di-encode:", KOLOM_KATEGORIKAL)
print("\nContoh data setelah encoding:")
print(df.head())


print("\n" + "=" * 60)
print("STEP 5: Memisahkan fitur (X) dan target (y)")
print("=" * 60)

# X = semua kolom KECUALI kolom target (HeartDisease)
# y = kolom target yang ingin diprediksi (0 = tidak berisiko, 1 = berisiko)
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# Menyimpan urutan nama kolom fitur, supaya saat prediksi nanti
# di app.py, urutan datanya PERSIS SAMA seperti saat training.
nama_fitur = X.columns.tolist()
print("Fitur (X):", nama_fitur)
print("Target (y): HeartDisease")


print("\n" + "=" * 60)
print("STEP 6: Membagi data training (80%) dan testing (20%)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% data untuk testing
    random_state=42,    # angka tetap supaya hasil bisa direproduksi ulang
    stratify=y           # menjaga proporsi kelas 0 dan 1 tetap seimbang
)

print(f"Data training : {X_train.shape[0]} baris")
print(f"Data testing  : {X_test.shape[0]} baris")


print("\n" + "=" * 60)
print("STEP 7: Melatih model DecisionTreeClassifier")
print("=" * 60)

# max_depth dibatasi supaya pohon tidak terlalu dalam/rumit (overfitting)
# dan masih mudah divisualisasikan untuk keperluan presentasi.
model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42,
    criterion="entropy"  # ukuran untuk memilih split terbaik di tiap node
)

model.fit(X_train, y_train)
print("Model selesai dilatih.")


print("\n" + "=" * 60)
print("STEP 8: Evaluasi model")
print("=" * 60)

y_pred = model.predict(X_test)

# Accuracy: persentase prediksi yang benar dari seluruh data testing
akurasi = accuracy_score(y_test, y_pred)
print(f"Accuracy Score : {akurasi * 100:.2f}%")

# Confusion Matrix: tabel perbandingan prediksi vs label asli
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Classification Report: precision, recall, f1-score per kelas
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Tidak Berisiko", "Berisiko"]))


print("\n" + "=" * 60)
print("STEP 9: Membuat visualisasi Decision Tree")
print("=" * 60)

plt.figure(figsize=(22, 10))
plot_tree(
    model,
    feature_names=nama_fitur,
    class_names=["Tidak Berisiko", "Berisiko"],
    filled=True,        # warna node sesuai mayoritas kelas
    rounded=True,
    fontsize=8
)
plt.title("Visualisasi Decision Tree - Klasifikasi Risiko Penyakit Jantung")
plt.savefig("decision_tree.png", dpi=150, bbox_inches="tight")
print("Visualisasi pohon keputusan disimpan sebagai 'decision_tree.png'")


print("\n" + "=" * 60)
print("STEP 10: Menyimpan model dan label encoder")
print("=" * 60)

# Menyimpan model yang sudah dilatih, supaya app.py tidak perlu
# training ulang setiap kali website dijalankan.
joblib.dump(model, "model.pkl")

# Menyimpan label encoder (dan urutan nama fitur) supaya app.py bisa
# mengubah input form (teks) menjadi angka dengan cara yang SAMA
# seperti saat training.
joblib.dump({
    "encoders": label_encoders,
    "nama_fitur": nama_fitur
}, "label_encoder.pkl")

print("model.pkl dan label_encoder.pkl berhasil disimpan.")
print("\nTraining selesai! Sekarang kamu bisa menjalankan: python app.py")
