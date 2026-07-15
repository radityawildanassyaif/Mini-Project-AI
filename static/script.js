// =================================================================
// script.js
// -----------------------------------------------------------------
// Mengatur interaksi di sisi frontend:
//   1. Menangkap submit form
//   2. Mengirim data form ke backend Flask (endpoint /predict)
//   3. Menampilkan loading animation selama menunggu hasil model
//   4. Merender hasil prediksi (status, probabilitas, warna)
// =================================================================

const form = document.getElementById("predict-form");
const submitBtn = document.getElementById("submit-btn");

const loadingSection = document.getElementById("loading-section");
const errorSection = document.getElementById("error-section");
const resultSection = document.getElementById("result-section");
const errorMessageEl = document.getElementById("error-message");
const retryBtn = document.getElementById("retry-btn");

const resultCard = document.getElementById("result-card");
const resultStatus = document.getElementById("result-status");
const resultLabel = document.getElementById("result-label");
const probAmanBar = document.getElementById("prob-aman-bar");
const probAmanText = document.getElementById("prob-aman-text");
const probRisikoBar = document.getElementById("prob-risiko-bar");
const probRisikoText = document.getElementById("prob-risiko-text");

function showSection(el) { el.hidden = false; }
function hideSection(el) { el.hidden = true; }

retryBtn.addEventListener("click", () => {
  hideSection(errorSection);
});

form.addEventListener("submit", async (event) => {
  // Mencegah form melakukan reload halaman (perilaku default HTML form)
  event.preventDefault();

  // Mengambil semua data dari form menjadi satu object
  const formData = new FormData(form);
  const payload = {
    Age: formData.get("Age"),
    Sex: formData.get("Sex"),
    ChestPainType: formData.get("ChestPainType"),
    RestingBP: formData.get("RestingBP"),
    Cholesterol: formData.get("Cholesterol"),
    FastingBS: formData.get("FastingBS"),
    RestingECG: formData.get("RestingECG"),
    MaxHR: formData.get("MaxHR"),
    ExerciseAngina: formData.get("ExerciseAngina"),
    Oldpeak: formData.get("Oldpeak"),
    ST_Slope: formData.get("ST_Slope"),
  };

  // Reset tampilan sebelumnya, tampilkan loading
  hideSection(resultSection);
  hideSection(errorSection);
  showSection(loadingSection);
  submitBtn.disabled = true;
  submitBtn.textContent = "MEMPROSES...";

  try {
    // Mengirim data form ke backend Flask menggunakan fetch (metode POST)
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const result = await response.json();

    if (!response.ok || !result.success) {
      throw new Error(result.error || "Terjadi kesalahan yang tidak diketahui.");
    }

    renderHasil(result.data);
    showSection(resultSection);
    resultSection.scrollIntoView({ behavior: "smooth" });

  } catch (error) {
    errorMessageEl.textContent = error.message;
    showSection(errorSection);
    errorSection.scrollIntoView({ behavior: "smooth" });

  } finally {
    hideSection(loadingSection);
    submitBtn.disabled = false;
    submitBtn.textContent = "PREDIKSI";
  }
});

// Menampilkan hasil prediksi ke kartu hasil, termasuk warna sesuai status
function renderHasil(data) {
  // Reset class warna sebelumnya
  resultCard.classList.remove("is-safe", "is-risk");

  if (data.hasil_prediksi === 1) {
    // Berisiko -> merah
    resultStatus.textContent = "⚠️";
    resultLabel.textContent = "Berisiko Penyakit Jantung";
    resultCard.classList.add("is-risk");
  } else {
    // Tidak berisiko -> hijau
    resultStatus.textContent = "✅";
    resultLabel.textContent = "Tidak Berisiko Penyakit Jantung";
    resultCard.classList.add("is-safe");
  }

  // Mengisi bar dan teks probabilitas
  probAmanBar.style.width = `${data.probabilitas_aman}%`;
  probAmanText.textContent = `${data.probabilitas_aman}%`;

  probRisikoBar.style.width = `${data.probabilitas_berisiko}%`;
  probRisikoText.textContent = `${data.probabilitas_berisiko}%`;
}
