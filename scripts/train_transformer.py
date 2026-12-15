"""Fine-tune pretrained DistilBERT, masking unknown fields rather than inventing O labels."""
import argparse,json,random,time
from pathlib import Path
from docwise.document import Word
from docwise.extraction import FIELDS,baseline
from docwise.partial import HEAD_LABELS,field_targets,aligned_targets,partial_loss,decode_heads
from docwise.transformer import windows,Transformer
from docwise.evaluation import read_rows,score,audit_splits,digest

def collate(tokenizer,examples):
    import torch
    features=[x[0] for x in examples];padded=tokenizer.pad(features,return_tensors='pt');n=padded['input_ids'].shape[1]
    if tokenizer.padding_side!='right':raise ValueError('DOCWISE requires right padding.')
    labels=torch.full((len(examples),n,len(FIELDS)),-100,dtype=torch.long)
    for i,(_,y) in enumerate(examples):labels[i,:len(y)]=torch.tensor(y)
    return padded,labels

def summarize(report):
    # Do not publish raw receipt contents by default.
    return {k:v for k,v in report.items() if k!='predictions'}

def main():
    import torch
    from transformers import AutoTokenizer,AutoModelForTokenClassification
    from torch.utils.data import DataLoader
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/sroie');p.add_argument('--out',default='models/sroie-distilbert');p.add_argument('--revision',required=True);p.add_argument('--base-path',help='Optional already downloaded local DistilBERT base checkpoint');p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=8);p.add_argument('--device',default='auto');p.add_argument('--save-predictions',action='store_true');a=p.parse_args();random.seed(17);torch.manual_seed(17)
    if a.epochs<1 or a.batch<1:raise ValueError('Positive epoch and batch counts required.')
    device=a.device if a.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu');root=Path(a.data);paths={s:root/(s+'.jsonl') for s in ('train','validation','test')};splits={s:read_rows(f) for s,f in paths.items()};audit=audit_splits(splits)
    if any(not v for v in splits.values()):raise ValueError('Empty train/validation/test split.')
    base='distilbert/distilbert-base-uncased';opts={}
    if a.base_path:base=a.base_path;rev=a.revision;opts={'local_files_only':True}
    else:
        from huggingface_hub import HfApi
        rev=HfApi().model_info(base,revision=a.revision).sha;opts={'revision':rev}
    tok=AutoTokenizer.from_pretrained(base,use_fast=True,**opts);m=AutoModelForTokenClassification.from_pretrained(base,num_labels=len(HEAD_LABELS),id2label=dict(enumerate(HEAD_LABELS)),label2id={v:i for i,v in enumerate(HEAD_LABELS)},use_safetensors=True,**opts).to(device)
    examples=[];coverage={f:0 for f in FIELDS}
    for r in splits['train']:
        words=[Word(**w) for w in r['words']];targets=field_targets(r)
        for k,f in enumerate(FIELDS):coverage[f]+=any(y[k] in (1,2) for y in targets)
        for start,end,enc in windows(tok,words):examples.append((dict(enc),aligned_targets(enc,targets,start)))
    if not examples or not all(coverage.values()):raise ValueError('Training has no positive aligned supervision for at least one field; inspect manifest.')
    loader=DataLoader(examples,batch_size=a.batch,shuffle=True,collate_fn=lambda x:collate(tok,x),generator=torch.Generator().manual_seed(17));optim=torch.optim.AdamW(m.parameters(),lr=3e-5);out=Path(a.out)
    if out.exists():raise ValueError('Output directory already exists; choose a fresh experiment directory.')
    out.mkdir(parents=True);best=-1;history=[];start_time=time.perf_counter()
    for epoch in range(a.epochs):
        m.train();losses=[]
        for inputs,labels in loader:
            optim.zero_grad();logits=m(**{k:v.to(device) for k,v in inputs.items()}).logits;loss=partial_loss(logits,labels.to(device),torch.tensor([.25,1.,1.],device=device));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);optim.step();losses.append(float(loss.detach().cpu()))
        infer=Transformer.__new__(Transformer);infer.torch=torch;infer.tok=tok;infer.model=m.eval();infer.device=device;infer.threshold=.55
        val=splits['validation'];cache={tuple((w['text'],w['page'],w['line']) for w in r['words']):infer.probabilities([Word(**w) for w in r['words']]) for r in val}
        def extraction(w,t):return decode_heads(w,cache[tuple((x.text,x.page,x.line) for x in w)],'distilbert-ner',t)
        trial=[(score(val,lambda w:extraction(w,t))['micro']['f1'],t) for t in (.35,.5,.65,.8)];f1,threshold=max(trial,key=lambda x:(x[0],x[1]));history.append(dict(epoch=epoch+1,loss=sum(losses)/len(losses),validation_f1=f1,threshold=threshold));print(history[-1],flush=True)
        if f1>best:
            best=f1;m.save_pretrained(out,safe_serialization=True);tok.save_pretrained(out);(out/'threshold.json').write_text(json.dumps({'threshold':threshold}))
    threshold=json.loads((out/'threshold.json').read_text())['threshold'];model=Transformer(out,threshold,device)
    def metric(rows,fn):
        a=score(rows,fn);return a if args_save else summarize(a)
    args_save=a.save_predictions
    report=dict(model=base,revision=rev,scope='annotated transcript' if 'synthetic' not in a.data else 'synthetic only',label_policy='independent field BIO heads; masked unresolved fields',audit=audit,training_positive_documents=coverage,split_hashes={s:digest(f) for s,f in paths.items()},history=history,baseline=metric(splits['test'],baseline),transformer=metric(splits['test'],model.extract),training_seconds=round(time.perf_counter()-start_time,2))
    if (root/'manifest.json').exists():report['dataset_manifest']=json.loads((root/'manifest.json').read_text())
    if (root/'ocr-test.jsonl').exists():
        rows=read_rows(root/'ocr-test.jsonl');assert [r['id'] for r in rows]==[r['id'] for r in splits['test']];report['ocr_test']={'baseline':metric(rows,baseline),'transformer':metric(rows,model.extract)}
    (out/'evaluation.json').write_text(json.dumps(report,indent=2));print('Held-out F1:',report['transformer']['micro']['f1'])
if __name__=='__main__':main()
