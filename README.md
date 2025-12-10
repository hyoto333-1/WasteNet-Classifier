# WasteNet Classifier: MobileNetV2 Fine-Tuning

## 📝 Deskripsi Proyek

**WasteNet Classifier** adalah proyek untuk membangun model klasifikasi gambar sampah menjadi dua kategori utama: **Organik** dan **Anorganik**.

Model ini dikembangkan menggunakan arsitektur **MobileNetV2** melalui dua tahapan pelatihan:
1. **Feature Extraction:** Melatih hanya head klasifikasi baru di atas base model yang sudah pre-trained.
2. **Fine-Tuning:** Melatih ulang seluruh atau sebagian lapisan base model untuk menyesuaikan bobotnya dengan dataset sehingga meningkatkan performa.

## 🛠️ Instalasi dan Lingkungan

Proyek ini dirancang untuk dijalankan di lingkungan yang memiliki akses ke **GPU** (mis. Google Colab dengan GPU T4) untuk mempercepat pelatihan.

### Persyaratan Sistem
- Bahasa: Python 3.x
- Disarankan: GPU (mis. NVIDIA T4)

### Dependensi (Library)
Berikut library utama yang digunakan (tambahan mungkin diperlukan sesuai notebook):

pip install tensorflow keras matplotlib scikit-learn opencv-python seaborn

## 🚀 Penggunaan

Notebook utama: `klasifikasi_gambar_sampah.ipynb`

1. Pelatihan Ulang (jika ingin melatih dari awal)
   - Upload dataset terstruktur (sub-direktori `Organik/` dan `Anorganik/`) ke Colab/lokal.
   - Jalankan semua sel di `klasifikasi_gambar_sampah.ipynb`.
   - Model akhir hasil Fine-Tuning disimpan sebagai `model_FT.h5`.

2. Prediksi Menggunakan Model Terlatih
   - Model mengharapkan input gambar ukuran 224x224 piksel, dinormalisasi (nilai/255.0).

Contoh fungsi inferensi:

```python
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model('model_FT.h5')

# Ukuran target gambar (MobileNetV2)
image_height = 224
image_width = 224

def preprocess_image(path, size=(image_height, image_width)):
    img = image.load_img(path, target_size=size)
    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

img_path = 'gambar_sampah_baru.jpg'
pred = model.predict(preprocess_image(img_path))

label_map = {0: "Organik", 1: "Anorganik"}
label = label_map[int(pred[0][0] > 0.5)]

print(f"Prediksi: {label}")
print(f"Confidence Score: {pred[0][0]:.4f}")
```

## 📈 Hasil dan Metrik

Akurasi (contoh hasil latihan):
- Feature Extraction: train = 91.9, val = 91.6, test = 91.3
- Fine-Tuning (Final): train = 95.4, val = 90.8, test = 92.3

hasil sedikit bias ke label organik karena jumlah data label organik lebih banyak

## Catatan
- Pastikan dataset terstruktur dengan benar.
