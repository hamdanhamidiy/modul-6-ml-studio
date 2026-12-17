# Menyiapkan model asli untuk ML Studio Modul 6

Sumber hasil training yang sudah ditemukan: Google Drive > Modul6_ML_Studio > deployment_artifacts.
Hasil berisi image/resnet101_final.keras, text/bert_model/model.safetensors, tabular/tabnet_transfer.zip, dan tabular/preprocessor.joblib.

## Di Google Colab
1. Mount Google Drive (akun yang menyimpan training artifacts).
2. Clone repository ini ke /content/modul-6-ml-studio, install Git LFS dan dependensi pada requirements-full.txt.
3. Jalankan `python prepare_models_from_drive.py` **dari folder repository**, dan inspeksi `models/*.json`.
4. Jalankan smoke test di lingkungan yang cukup RAM: `python -c "import inference as m; print({k:m.missing(k) for k in ['image','text','tabular']})"`. Semua daftar harus kosong.
5. Lakukan uji load setiap model dan prediksi data baru. Khusus TabNet periksa transformasi kategori/kelas. Jangan langsung mengubah deployment publik jika uji gagal.
6. `git lfs install && git add .gitattributes models/ && git commit -m "Add trained model artifacts" && git push origin main`.
7. Jika Git LFS melebihi kuota GitHub, jangan paksa push: simpan artefak pada hosting privat yang memberi akses terautentikasi ke server, bukan menjadikan seluruh Drive publik.
8. Setelah artefak tersedia di deploy, ubah `requirements.txt` menjadi dependensi `requirements-full.txt` sesuai versi yang diuji dan reboot Streamlit.

## Status
Script staging saja bukan deployment model. GitHub default branch belum berisi bobot model sampai langkah push selesai.
Tinjau penggunaan RAM/CPU untuk memuat BERT + TensorFlow + PyTorch TabNet di Streamlit Community Cloud; ketiganya mungkin tidak muat bersama.
Jangan menambahkan personal access token ke notebook, source Git, atau file terbuka.
