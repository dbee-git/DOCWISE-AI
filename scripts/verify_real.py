"""Re-evaluate shipped real-data checkpoint in Python on pinned test metadata.
Compare the result with the recorded JS reference; no tuning, no raw output.
"""
import argparse,json,hashlib
from pathlib import Path
from docwise.real_hashed import RealHashed
from docwise.extraction import baseline
from docwise.evaluation import score
from scripts.prepare_sroie import convert
from scripts.fetch_metadata import BLOBS

def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata',default='data/sroie-metadata');p.add_argument('--out',default='reports/sroie-python-reproduction.json');a=p.parse_args();f=Path(a.metadata)/'test/metadata.jsonl';b=f.read_bytes()
    if hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()!=BLOBS['test']:raise ValueError('Test metadata hash does not match pinned source.')
    rows=[convert(json.loads(x),'test',i) for i,x in enumerate(b.decode().splitlines()) if x.strip()];m=RealHashed('models/real-hashed');record=json.loads(Path('reports/sroie-hashed-evaluation.json').read_text());out={'scope':'Python runtime reproduction on pinned SROIE transcript test; no OCR'}
    for k,fn in [('baseline',baseline),('model',m.extract)]:
        z=score(rows,fn);out[k]={k:v for k,v in z.items() if k!='predictions'};out[k]['reference_f1']=record[k]['micro']['f1'];out[k]['f1_delta']=z['micro']['f1']-record[k]['micro']['f1'];print(k,'Python F1',z['micro']['f1'],'JS reference',record[k]['micro']['f1'])
    Path(a.out).write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
