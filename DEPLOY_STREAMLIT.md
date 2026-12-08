# Deploy ML Studio

1. Buka https://share.streamlit.io/ dan hubungkan GitHub.
2. Pilih Create app. Repository `hamdanhamidiy/modul-6-ml-studio`, branch `main`, main file `app.py`. Gunakan Python 3.11.
3. Deploy. Dependensi default ringan untuk preview UI. Prediksi dinonaktifkan hingga bobot tersedia.

## Inference penuh

Jalankan kode ekspor pada akhir notebook asli yang sesuai di Colab. Ekstrak artefak ke models/ atau ML_MODEL_DIR. Gunakan requirements-full.txt untuk instalasi lokal. Cloud memerlukan storage dan dependensi penuh; belum dikonfigurasi. Jangan commit bobot besar atau data pribadi ke repository publik.

## Extra model Flask

`cd extra_model`, `pip install -r requirements.txt`, `python train.py`, `python app.py`. Buka http://localhost:5000. Flask berjalan terpisah dari Streamlit.
