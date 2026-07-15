from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

from utils.preprocessing import encode_input_form

# Membuat instance aplikasi Flask
app = Flask(__name__)

try:
    model = joblib.load("model.pkl")
    data_encoder = joblib.load("label_encoder.pkl")
    encoders = data_encoder["encoders"]
    nama_fitur = data_encoder["nama_fitur"]
    print("Model dan label encoder berhasil dimuat.")
except FileNotFoundError:
    # Jika file belum ada, beri tahu pengguna untuk training dulu
    model = None
    encoders = None
    nama_fitur = None
    print("PERINGATAN: model.pkl / label_encoder.pkl tidak ditemukan.")
    print("Jalankan 'python train_model.py' terlebih dahulu.")


@app.route("/")
def home():
    """
    Menampilkan halaman utama berisi form input data kesehatan.
    """
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Menerima data form dari JavaScript (fetch), memprosesnya,
    lalu mengembalikan hasil prediksi dalam format JSON.

    Data dikirim dari frontend dalam format JSON, contoh:
    {
        "Age": "45",
        "Sex": "M",
        "ChestPainType": "ATA",
        "RestingBP": "130",
        "Cholesterol": "250",
        "FastingBS": "0",
        "RestingECG": "Normal",
        "MaxHR": "150",
        "ExerciseAngina": "N",
        "Oldpeak": "1.2",
        "ST_Slope": "Up"
    }
    """
    # Jika model belum berhasil dimuat (belum training), beri pesan jelas
    if model is None:
        return jsonify({
            "success": False,
            "error": "Model belum tersedia. Jalankan 'python train_model.py' terlebih dahulu."
        }), 500

    try:
        data_form = request.get_json()

        if not data_form:
            return jsonify({"success": False, "error": "Data form tidak ditemukan."}), 400

        # Validasi: pastikan semua field wajib terisi
        field_wajib = [
            "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol",
            "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina",
            "Oldpeak", "ST_Slope"
        ]
        for field in field_wajib:
            if data_form.get(field) in (None, ""):
                return jsonify({
                    "success": False,
                    "error": f"Field '{field}' wajib diisi."
                }), 400

        # ---------- KONVERSI TIPE DATA ----------
        # Data dari form HTML selalu berbentuk teks (string), jadi
        # kolom numerik perlu diubah dulu ke int/float.
        data_numerik = {
            "Age": int(data_form["Age"]),
            "Sex": data_form["Sex"],                     # masih teks, di-encode di bawah
            "ChestPainType": data_form["ChestPainType"],  # masih teks
            "RestingBP": int(data_form["RestingBP"]),
            "Cholesterol": int(data_form["Cholesterol"]),
            "FastingBS": int(data_form["FastingBS"]),
            "RestingECG": data_form["RestingECG"],         # masih teks
            "MaxHR": int(data_form["MaxHR"]),
            "ExerciseAngina": data_form["ExerciseAngina"], # masih teks
            "Oldpeak": float(data_form["Oldpeak"]),
            "ST_Slope": data_form["ST_Slope"],              # masih teks
        }

        # ---------- ENCODING DATA KATEGORIKAL ----------
        # Mengubah kolom teks (Sex, ChestPainType, dst) menjadi angka,
        # menggunakan encoder yang SAMA PERSIS seperti saat training.
        data_encoded = encode_input_form(data_numerik, encoders)

        # ---------- SUSUN JADI DATAFRAME ----------
        # Urutan kolom HARUS SAMA PERSIS seperti saat training model,
        # makanya dipakai 'nama_fitur' yang disimpan di label_encoder.pkl.
        df_input = pd.DataFrame([data_encoded])[nama_fitur]

        # ---------- PREDIKSI ----------
        hasil_prediksi = int(model.predict(df_input)[0])  # 0 atau 1
        probabilitas = model.predict_proba(df_input)[0]   # [prob_0, prob_1]

        # Menyusun hasil yang akan dikirim ke frontend
        if hasil_prediksi == 1:
            status = "Berisiko"
            pesan = "Berisiko Penyakit Jantung"
        else:
            status = "Aman"
            pesan = "Tidak Berisiko Penyakit Jantung"

        return jsonify({
            "success": True,
            "data": {
                "hasil_prediksi": hasil_prediksi,
                "status": status,
                "pesan": pesan,
                "probabilitas_aman": round(probabilitas[0] * 100, 2),
                "probabilitas_berisiko": round(probabilitas[1] * 100, 2),
            }
        })

    except ValueError:
        # Terjadi jika user memasukkan teks pada field yang seharusnya angka
        return jsonify({
            "success": False,
            "error": "Pastikan semua field numerik diisi dengan angka yang valid."
        }), 400

    except Exception as e:
        return jsonify({"success": False, "error": f"Terjadi kesalahan: {e}"}), 500


# Menjalankan server Flask
if __name__ == "__main__":
    # debug=True berguna saat development (auto-reload & pesan error detail)
    app.run(debug=True, port=5000)
