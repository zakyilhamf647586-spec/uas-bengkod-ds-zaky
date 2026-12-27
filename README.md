# Prediksi Keinginan Pindah Kerja Peserta Pelatihan

**UAS Bengkel Koding Data Science 2026/2027**  
Zaky Ilham Ferdiansyah

Aplikasi ini memperkirakan **keinginan** pindah kerja setelah pendaftaran dan tes awal, sebelum pelatihan. Ini demo akademik, bukan keputusan rekrutmen atau kepastian bahwa peserta akan mengundurkan diri.

## Menjalankan aplikasi

Gunakan Python 3.12. Dari folder yang berisi `app.py`, jalankan perintah berikut di lingkungan virtual baru.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
streamlit run app.py
```

Buka alamat lokal di terminal. Biarkan contoh sintetis terisi dan klik **Prediksi**. Contoh awal menghasilkan **Tidak ingin pindah kerja** dengan skor kelas 1 sekitar **38,8%**. Untuk mengecek validasi, masukkan indeks pembangunan kota `1.5`; aplikasi akan meminta angka antara 0 dan 1.

## Streamlit Community Cloud

1. Unggah seluruh isi folder ini ke tingkat teratas repositori GitHub. Jangan unggah ZIP atau CSV data peserta.
2. Di [Streamlit Community Cloud](https://share.streamlit.io/), pilih **Create app**, repositori, branch yang dipakai (misalnya `main`), dan **Main file path** `app.py`.
3. Pilih **Python 3.12** di **Advanced settings**. Aplikasi tidak memerlukan secrets atau file data tambahan. Klik **Deploy**.
4. Uji tombol **Prediksi** dan cek URL aplikasi dari jendela privat tanpa login. Publikasikan hanya jika diizinkan.

## Model dan data

Tuned Random Forest dengan 100 pohon, kedalaman maksimal 12, dan minimal 2 contoh per daun. Model dan preprocessing disimpan bersama dalam `model_best.joblib`. File `bengkod_model.py` memuat fungsi dan kelas yang diperlukan saat membuka model. `model_metadata.json` menyimpan urutan fitur dan SHA-256 model. `example_input.json` hanya berisi contoh buatan.

Dari 25.000 baris, tersisa 19.158 profil unik. Model dipilih dari validasi silang 5-fold pada 15.326 profil latih (F1 kelas 1 **65,47%**). Pada 3.832 profil uji, F1 **66,15%**, precision **58,79%**, recall **75,60%**, akurasi **80,72%**. Rincian sembilan model ada di `comparison_9_models.csv`.

Semua model memakai 18 fitur. ID, pengajuan resign, aktivitas LinkedIn, jam pelatihan, jumlah modul selesai, sertifikasi IT, kode departemen, dan tanggal daftar tidak menjadi masukan. Kelas yang lebih jarang diberi bobot lebih besar pada model terpilih. Probabilitas belum dikalibrasi. Pengujian pada peserta baru tetap diperlukan.

## Notebook

`Final_Kumulatif_Lengkap_Zaky_FINAL.ipynb` memuat kode dan penjelasan proyek. Keluaran sel dibersihkan untuk mencegah publikasi contoh baris peserta. Untuk menjalankan ulang eksperimen, pakai CSV resmi `UAS_DS_BENGKOD.csv` yang Anda miliki secara sah. File ini tidak dibutuhkan aplikasi. Notebook juga memerlukan Matplotlib, Seaborn, dan IPython selain dependensi aplikasi.

Gunakan hanya file model dari sumber tepercaya. Jangan memisahkan file model, modul Python, metadata, dan contoh input saat mengunggah.
