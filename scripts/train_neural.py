"""Train local transformer from random initialization. No downloads."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from docwise.document import Word
from docwise.neural import Net,Neural,encode,ranges,save
from docwise.partial import field_targets,partial_loss,decode_heads
from docwise.evaluation import read_rows,score,audit_splits,digest
from docwise.extraction import baseline

def tensors(rows):
    out=[]
    for r in rows:
        x=encode([Word(**w) for w in r['words']]);y=np.array(field_targets(r),dtype=np.int64)
        out.extend((x[a:b],y[a:b]) for a,b in ranges(len(x)))
    return out

def batch(examples):
    n=max(len(x) for x,y in examples);x=torch.zeros((len(examples),n,10),dtype=torch.long);y=torch.full((len(examples),n,4),-100,dtype=torch.long);mask=torch.zeros((len(examples),n),dtype=torch.bool)
    for i,(a,b) in enumerate(examples):x[i,:len(a)]=torch.from_numpy(a);y[i,:len(a)]=torch.from_numpy(b);mask[i,:len(a)]=True
    return x,y,mask

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/synthetic');p.add_argument('--out',default='models/synthetic-transformer');p.add_argument('--report',default='reports/neural-evaluation.json');p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch',type=int,default=32);a=p.parse_args()
    if 'synthetic' not in a.data:raise ValueError('This shipped checkpoint experiment is for synthetic data only.')
    random.seed(17);torch.manual_seed(17);torch.set_num_threads(2)
    paths={s:Path(a.data)/(s+'.jsonl') for s in ('train','validation','test')};splits={s:read_rows(f) for s,f in paths.items()};audit=audit_splits(splits);examples=tensors(splits['train']);rng=random.Random(17);net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01);history=[];best=-1;root=Path(a.out);t0=time.perf_counter()
    for epoch in range(a.epochs):
        net.train();rng.shuffle(examples);losses=[]
        for i in range(0,len(examples),a.batch):
            x,y,mask=batch(examples[i:i+a.batch]);opt.zero_grad();loss=partial_loss(net(x,mask),y,torch.tensor([.25,1.,1.]));loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(loss.item())
        m=Neural(net=net);val=splits['validation'];cache={r['id']:m.probabilities([Word(**w) for w in r['words']]) for r in val};i_by_text={tuple((w['text'],w['page'],w['line']) for w in r['words']):r['id'] for r in val}
        def infer(w,t):return decode_heads(w,cache[i_by_text[tuple((x.text,x.page,x.line) for x in w)]],'tiny-transformer-ner',t)
        f1,thr=max((score(val,lambda w:infer(w,t))['micro']['f1'],t) for t in (.35,.5,.65,.8))
        record=dict(epoch=epoch+1,loss=round(sum(losses)/len(losses),5),validation_f1=f1,threshold=thr);history.append(record);print(record,flush=True)
        if f1>best:best=f1;save(net,root,thr)
    m=Neural(root);test=splits['test'];report=dict(scope='synthetic text-only; same v1 test previously inspected; exploratory comparison',model='randomly initialized 2-layer PyTorch TransformerEncoder',train_documents=len(splits['train']),train_tokens=sum(len(r['words']) for r in splits['train']),parameters=sum(x.numel() for x in m.net.parameters()),audit=audit,split_hashes={s:digest(f) for s,f in paths.items()},history=history,model_sha256=digest(root/'weights.npz'),threshold=m.threshold,training_seconds=round(time.perf_counter()-t0,2),baseline=score(test,baseline),transformer=score(test,m.extract))
    Path(a.report).write_text(json.dumps(report,indent=2));print('Test F1',report['transformer']['micro']['f1'],flush=True)
if __name__=='__main__':main()
