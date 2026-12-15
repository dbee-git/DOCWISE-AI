"""Evaluate a frozen local v2 DistilBERT checkpoint on prepared real rows.
Uses the saved validation threshold. No tuning, no per-document values exported.
"""
import argparse,json
from pathlib import Path
from docwise.transformer import Transformer
from docwise.evaluation import score,read_rows,digest
from docwise.extraction import baseline
from docwise.fusion import combine

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');a=p.parse_args();root=Path(a.checkpoint);data=Path(a.data);threshold=json.loads((root/'threshold.json').read_text())['threshold'];m=Transformer(root,threshold,a.device);report={'scope':'frozen checkpoint; no threshold tuning; post-test fusion is exploratory','threshold':threshold}
    for name in ('test','ocr-test'):
        path=data/(name+'.jsonl')
        if not path.exists():continue
        rows=read_rows(path);base=score(rows,baseline);pred=score(rows,m.extract);report[name]={'sha256':digest(path),'baseline':{k:v for k,v in base.items() if k!='predictions'},'transformer':{k:v for k,v in pred.items() if k!='predictions'}}
        fusion=score(rows,lambda w:combine(baseline(w),m.extract(w)));report[name]['fusion_exploratory']={k:v for k,v in fusion.items() if k!='predictions'}
    if 'test' not in report:raise ValueError('Missing test set.')
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print('Report written:',out)
if __name__=='__main__':main()
