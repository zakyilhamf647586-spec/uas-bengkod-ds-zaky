from pathlib import Path
import json,math
import streamlit as st
from bengkod_model import load_model,predict_records,keep_cols
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja",page_icon="📊",layout="wide")
@st.cache_resource
def get_model():return load_model(ROOT)
model,meta=get_model()
st.title("Prediksi Keinginan Pindah Kerja")
st.caption("Demo UAS Bengkel Koding Data Science · Zaky Ilham Ferdiansyah")
st.info("Prediksi setelah pendaftaran dan tes awal, sebelum pelatihan. Demo akademik, bukan keputusan rekrutmen.")
defaults=json.loads((ROOT/'example_input.json').read_text(encoding='utf-8'))[0]
labels={"kode_kota":"Kode kota","indeks_pembangunan_kota":"Indeks pembangunan kota (0–1)","jenis_kelamin":"Jenis kelamin",
 "pengalaman_relevan":"Pengalaman relevan","status_kuliah":"Status kuliah","pendidikan":"Pendidikan","jurusan":"Jurusan",
 "lama_pengalaman_thn":"Lama pengalaman (tahun / interval)","ukuran_perusahaan":"Ukuran perusahaan","tipe_perusahaan":"Tipe perusahaan",
 "jeda_pindah_kerja_thn":"Jeda pindah kerja (tahun / interval)","sumber_info":"Sumber informasi","skor_tes_awal":"Skor tes awal",
 "skor_kepuasan_kerja":"Skor kepuasan kerja","persentase_kenaikan_gaji":"Kenaikan gaji (%)",
 "jarak_rumah_ke_kantor_km":"Jarak rumah–kantor (km)","kegiatan_ekstrakurikuler":"Kegiatan ekstrakurikuler",
 "estimasi_gaji_bulanan_juta":"Estimasi gaji bulanan (juta rupiah)"}
numbers={"indeks_pembangunan_kota","skor_tes_awal","skor_kepuasan_kerja","persentase_kenaikan_gaji","jarak_rumah_ke_kantor_km","estimasi_gaji_bulanan_juta"}
sections=[
 ("Profil",["kode_kota","indeks_pembangunan_kota","jenis_kelamin","status_kuliah","pendidikan","jurusan"]),
 ("Pengalaman & pekerjaan",["pengalaman_relevan","lama_pengalaman_thn","ukuran_perusahaan","tipe_perusahaan","jeda_pindah_kerja_thn","skor_kepuasan_kerja"]),
 ("Kondisi & pendaftaran",["persentase_kenaikan_gaji","jarak_rumah_ke_kantor_km","estimasi_gaji_bulanan_juta","skor_tes_awal","sumber_info","kegiatan_ekstrakurikuler"])]
with st.form("prediction"):
    st.caption("Isi data sintetis atau kosongkan nilai yang tidak diketahui. Angka gunakan titik desimal. Nilai awal adalah contoh sintetis.")
    columns=st.columns(3);fields={}
    for block,(title,keys) in zip(columns,sections):
        with block:
            st.subheader(title)
            for key in keys:fields[key]=st.text_input(labels[key],value=str(defaults[key]),key=key)
    submitted=st.form_submit_button("Prediksi",type="primary")
if submitted:
    try:
        record={}
        for key in keep_cols:
            text=fields[key].strip()
            if not text:record[key]=None
            elif key in numbers:
                val=float(text)
                if not math.isfinite(val):raise ValueError(f"{labels[key]} harus angka berhingga.")
                if key=="indeks_pembangunan_kota" and not 0<=val<=1:raise ValueError("Indeks harus 0–1.")
                if key in {"jarak_rumah_ke_kantor_km","estimasi_gaji_bulanan_juta"} and val<0:raise ValueError(f"{labels[key]} tidak boleh negatif.")
                record[key]=val
            else:record[key]=text
        out=predict_records(model,record).iloc[0]
        label=int(out.prediksi);score=float(out.probabilitas_kelas_1)
        st.subheader("Hasil inferensi")
        c1,c2=st.columns(2)
        c1.metric("Prediksi kelas",meta["labels"][str(label)]);c2.metric("Probabilitas kelas 1",f"{score:.1%}")
        st.caption("Probabilitas model belum dikalibrasi, bukan kepastian peserta pindah kerja.")
    except (ValueError,TypeError) as e:st.error(str(e))
with st.expander("Informasi model dan keterbatasan"):
    st.write(f'{meta["scenario"]} — {meta["model"]}')
    st.write(f'F1 CV: {meta["cv"]["f1"]:.3f} ± {meta["cv_f1_std"]:.3f}')
    st.write("Model dikunci berdasarkan CV, bukan holdout. Perlu validasi eksternal dan fairness sebelum pemakaian nyata.")
