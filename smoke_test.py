from pathlib import Path
import json
from bengkod_model import load_model,predict_records
ROOT=Path(__file__).resolve().parent
model,meta=load_model(ROOT)
records=json.loads((ROOT/'example_input.json').read_text(encoding='utf-8'))
result=predict_records(model,records)
assert len(result)==3 and result.prediksi.isin([0,1]).all()
try: predict_records(model,{'kode_kota':'K1'})
except ValueError: pass
else: raise AssertionError('Schema guard gagal')
print(json.dumps({'status':'PASS','model':meta['model'],'predictions':result.to_dict(orient='records')},ensure_ascii=False))
