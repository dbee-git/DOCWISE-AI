import argparse,json
from pathlib import Path
from docwise.linear import train,Linear
from docwise.evaluation import read_rows,score,audit_splits,digest
from docwise.extraction import baseline

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/synthetic');p.add_argument('--model',default='models/synthetic-linear.json');p.add_argument('--report',default='reports/synthetic-evaluation.json');a=p.parse_args();root=Path(a.data);files={s:root/(s+'.jsonl') for s in ('train','validation','test')};splits={s:read_rows(f) for s,f in files.items()};audit=audit_splits(splits)
    if any(r.get('alignment_issues') for r in splits['train']):raise ValueError('Partial real-data labels require the field-masked transformer trainer; the single-head linear trainer only supports completely labelled data.')
    tokens,feats=train(splits['train'],a.model);model=Linear(a.model)
    trials=[]
    for threshold in [.25,.4,.55,.7,.85]:
        m=score(splits['validation'],lambda w:model.extract(w,threshold));trials.append((m['micro']['f1'],threshold))
    threshold=max(trials,key=lambda t:(t[0],t[1]))[1];o=json.loads(Path(a.model).read_text());o['threshold']=threshold;Path(a.model).write_text(json.dumps(o,separators=(',',':')));model=Linear(a.model)
    result=dict(scope='synthetic text-only' if 'synthetic' in a.data else 'annotated transcription; no OCR',counts={s:len(v) for s,v in splits.items()},audit=audit,split_hashes={s:digest(f) for s,f in files.items()},train_tokens=tokens,features=feats,validation_thresholds=trials,chosen_threshold=threshold,model_sha256=digest(a.model),baseline=score(splits['test'],baseline),linear_ner=score(splits['test'],model.extract))
    Path(a.report).parent.mkdir(exist_ok=True,parents=True);Path(a.report).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('baseline','linear_ner')}));print('Baseline:',result['baseline']['micro'],'NER:',result['linear_ner']['micro']);print('All fields exact:',result['baseline']['all_fields_exact'],result['linear_ner']['all_fields_exact'])
if __name__=='__main__':main()
