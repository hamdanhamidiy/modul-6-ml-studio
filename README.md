# ML Studio · Modul 6

[Buka dashboard Streamlit](https://modul-6-ml-studio-e8dbfat4pgvwf8mwuvnkc6.streamlit.app/)

| Menu | Data uji | Model |
|---|---|---|
| Gambar | Unggahan atau foto kamera, batu, gunting atau kertas | ResNet101 |
| Teks | Ulasan produk bahasa Inggris | BERT |
| Tabular | Profil contoh atau isian manual | TabNet transfer learning dan baseline |
| Iris | Empat ukuran bunga dalam cm | StandardScaler dan regresi logistik |

## Streamlit

Gunakan Python 3.11 dengan Git LFS terpasang. Dari root repo jalankan

    git lfs pull
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

PDM juga dikonfigurasi untuk pdm install dan pdm run start. Inferensi TabNet membaca models/tabnet_transform.json. Hanya untuk mengekspor ulang dari preprocessor.pkl tepercaya, jalankan python export_prep.py dengan scikit-learn 1.6.1. Di Streamlit Cloud gunakan main dan app.py. Jika mengganti versi paket, pastikan lingkungan aplikasi selesai dibangun ulang. Jumlah di navigasi memeriksa berkas. Lihat diagnostik untuk hasil percobaan terakhir di sesi aktif. Skor prediksi satu input berbeda dari akurasi data uji.

## Assignment tambahan · Flask

Dari root repo jalankan

    python -m pip install -r extra_model/requirements.txt
    python -m flask --app extra_model.app run

Buka http://127.0.0.1:5000/ lalu kirim formulir. Flask berjalan sebagai server terpisah. Flask dan Streamlit memakai extra_model/iris.json yang sudah dilatih. Untuk mereproduksi eksperimen jalankan python extra_model/train.py. Dataset Iris bawaan scikit-learn dibagi secara stratifikasi 120 data latih dan 30 data uji dengan seed 42. Standardisasi hanya dipelajari dari data latih. Contoh A, B dan C pada menu Iris untuk demonstrasi, bukan estimasi akurasi.

## Pemeriksaan sebelum demo

Uji foto tangan, ulasan positif dan negatif, kedua preset profil dan tiga sampel Iris. Pastikan setiap hasil berubah sesuai masukan. Periksa TabNet dengan python -m unittest discover -s tests -p test_assignment6.py setelah dependensi terpasang dan berkas model tersedia.

### Foto contoh ResNet101

Pilih Gambar → Contoh, klik Batu, Gunting, atau Kertas lalu Klasifikasikan gambar. Foto contoh memakai jalur prediksi yang sama dengan unggahan. Contoh ini untuk demonstrasi, bukan evaluasi independen.

Foto asli [Rock Paper Scissors Dataset oleh Laurence Moroney](https://laurencemoroney.com/datasets.html), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), dari arsip uji resmi `rps-test-set.zip` (TensorFlow Datasets). Hanya nama berkas diubah di `assets/samples/` dari `rock/testrock02-09.png`, `scissors/testscissors01-11.png`, dan `paper/testpaper02-00.png` menjadi `rock.png`, `scissors.png`, dan `paper.png` agar sesuai dengan distribusi data latih ResNet101 Modul 5.
