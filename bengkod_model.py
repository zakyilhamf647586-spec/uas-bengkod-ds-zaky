"""Portable preprocessing and inference for Bengkel Koding UAS."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
keep_cols=['kode_kota', 'indeks_pembangunan_kota', 'jenis_kelamin', 'pengalaman_relevan', 'status_kuliah', 'pendidikan', 'jurusan', 'lama_pengalaman_thn', 'ukuran_perusahaan', 'tipe_perusahaan', 'jeda_pindah_kerja_thn', 'sumber_info', 'skor_tes_awal', 'skor_kepuasan_kerja', 'persentase_kenaikan_gaji', 'jarak_rumah_ke_kantor_km', 'kegiatan_ekstrakurikuler', 'estimasi_gaji_bulanan_juta']
median_cols=['indeks_pembangunan_kota','skor_kepuasan_kerja','persentase_kenaikan_gaji','estimasi_gaji_bulanan_juta']
mean_cols=['jarak_rumah_ke_kantor_km']
clip_cols=['skor_tes_awal']
mode_cols=['status_kuliah','pendidikan','lama_pengalaman_thn','jeda_pindah_kerja_thn','sumber_info']
unknown_cols=[c for c in keep_cols if c not in median_cols+mean_cols+clip_cols+mode_cols]
numeric_keep=median_cols+mean_cols+clip_cols
categorical_keep=mode_cols+unknown_cols

PLACEHOLDERS={'','?','-','--','na','n/a','nan','none','null','unknown','tidak diketahui','tidak diisi','tidak diketahui/unknown'}
def clean_context(frame):
    # Deterministik, tidak mempelajari statistik dari data.
    z=frame.loc[:,keep_cols].copy()
    for c in categorical_keep:
        s=z[c].astype('string').str.strip().str.casefold()
        s=s.mask(s.isin(PLACEHOLDERS))
        if c=='lama_pengalaman_thn':
            s=s.str.replace(r'^([0-9]+)\s*tahun$' ,r'\1',regex=True)
        if c=='ukuran_perusahaan':
            s=s.mask(s.eq('oct-49'))
        z[c]=s.astype(object).where(s.notna(),np.nan)
    for c in numeric_keep:
        z[c]=pd.to_numeric(z[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    z['indeks_pembangunan_kota']=z['indeks_pembangunan_kota'].where(z['indeks_pembangunan_kota'].between(0,1))
    for c in ['jarak_rumah_ke_kantor_km','estimasi_gaji_bulanan_juta']:
        z[c]=z[c].where(z[c]>=0)
    return z

class IQRClipper(BaseEstimator,TransformerMixin):
    def __init__(self,factor=1.5): self.factor=factor
    def fit(self,X,y=None):
        a=np.asarray(X,dtype=float)
        self.q1_=np.nanquantile(a,.25,axis=0); self.q3_=np.nanquantile(a,.75,axis=0)
        iqr=self.q3_-self.q1_
        self.lower_=np.where(iqr>0,self.q1_-self.factor*iqr,-np.inf)
        self.upper_=np.where(iqr>0,self.q3_+self.factor*iqr,np.inf)
        self.n_samples_fit_=len(a)
        return self
    def transform(self,X):
        return np.clip(np.asarray(X,dtype=float),self.lower_,self.upper_)
    def get_feature_names_out(self,input_features=None):
        return np.asarray(input_features,dtype=object)

def num_pipeline(strategy,clip=False):
    steps=[]
    if clip: steps.append(('clip',IQRClipper()))
    steps.extend([('impute',SimpleImputer(strategy=strategy)),('scale',StandardScaler())])
    return Pipeline(steps)
def cat_pipeline(strategy):
    imp=SimpleImputer(strategy='constant',fill_value='__TIDAK_DIKETAHUI__') if strategy=='constant' else SimpleImputer(strategy='most_frequent')
    return Pipeline([('impute',imp),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=True))])
def make_pre():
    return Pipeline([
        ('clean',FunctionTransformer(clean_context,validate=False)),
        ('features',ColumnTransformer([
            ('median',num_pipeline('median'),median_cols),
            ('mean',num_pipeline('mean'),mean_cols),
            ('score',num_pipeline('median',clip=True),clip_cols),
            ('mode',cat_pipeline('most_frequent'),mode_cols),
            ('unknown',cat_pipeline('constant'),unknown_cols)
        ],remainder='drop',sparse_threshold=1.0))
    ])

def load_model(directory):
    directory=Path(directory)
    meta=json.loads((directory/'model_metadata.json').read_text(encoding='utf-8'))
    p=directory/'model_best.joblib'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=meta['model_sha256']:
        raise ValueError('Checksum model tidak cocok.')
    if meta['features']!=keep_cols: raise ValueError('Schema metadata tidak cocok.')
    return joblib.load(p),meta

def input_frame(records):
    if isinstance(records,dict):records=[records]
    if not isinstance(records,list) or not records: raise ValueError('Masukkan dictionary atau list dictionary nonkosong.')
    for i,r in enumerate(records):
        if not isinstance(r,dict): raise TypeError('Setiap record harus dictionary')
        missing=set(keep_cols)-set(r);extra=set(r)-set(keep_cols)
        if missing or extra:raise ValueError(f'Record {i}: kolom kurang={sorted(missing)}, ekstra={sorted(extra)}')
    return pd.DataFrame(records,columns=keep_cols)

def predict_records(model,records):
    X=input_frame(records);labels=model.predict(X).astype(int)
    proba=model.predict_proba(X)[:,list(model.classes_).index(1)]
    if not np.isfinite(proba).all() or not ((proba>=0)&(proba<=1)).all(): raise ValueError('Probabilitas tidak valid')
    return pd.DataFrame({'prediksi':labels,'probabilitas_kelas_1':proba})
