"""Offline Transformer encoder for word-level field BIO NER; random initialization.
Fixed hashed features and NPZ checkpoint (no executable pickle).
"""
import hashlib,json,re
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .extraction import FIELDS
from .partial import decode_heads
BUCKETS=2048; WIDTH=48; WINDOW=128; OVERLAP=24; NFEATURES=10

def bucket(s):return 1+int.from_bytes(hashlib.blake2b(s.encode(),digest_size=4).digest(),'little')%(BUCKETS-1)
def encode(words):
    rows=[]
    for i,w in enumerate(words):
        t=w.text.casefold();sh=re.sub(r'([aAd])\1+',r'\1',''.join('d' if c.isdigit() else 'A' if c.isupper() else 'a' if c.islower() else c for c in w.text))
        first=i==0 or (words[i-1].page,words[i-1].line)!=(w.page,w.line)
        last=i==len(words)-1 or (words[i+1].page,words[i+1].line)!=(w.page,w.line)
        keys=['token:'+t,'shape:'+sh,'prefix:'+t[:3],'suffix:'+t[-3:],'first:'+str(first),'last:'+str(last),'len:'+str(min(len(t),16)),'line:'+str(min(w.line,20)),'digit:'+str(any(c.isdigit() for c in t)),'upper:'+str(w.text.isupper())]
        rows.append([bucket(k) for k in keys])
    return np.asarray(rows,dtype=np.int64).reshape(-1,NFEATURES)
def ranges(n):
    start=0
    while start<n:
        end=min(n,start+WINDOW);yield start,end
        if end==n:break
        start=end-OVERLAP
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(BUCKETS,WIDTH,padding_idx=0);self.pos=nn.Embedding(WINDOW,WIDTH)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(WIDTH,4,96,dropout=.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,12))
    def forward(self,x,mask):
        h=self.emb(x).mean(dim=2)+self.pos(torch.arange(x.shape[1],device=x.device))[None,:,:]
        return self.head(self.encoder(h,src_key_padding_mask=~mask)).reshape(x.shape[0],x.shape[1],4,3)
def save(net,root,threshold):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(root/'weights.npz',**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
    (root/'config.json').write_text(json.dumps({'format':1,'architecture':'2-layer word feature transformer','fields':FIELDS,'threshold':threshold,'training':'synthetic receipts only','parameters':sum(x.numel() for x in net.parameters())},indent=2))
class Neural:
    def __init__(self,root=None,net=None,threshold=.5):
        if net is None:
            root=Path(root);cfg=json.loads((root/'config.json').read_text());assert cfg['format']==1 and tuple(cfg['fields'])==FIELDS
            net=Net();expected=net.state_dict()
            with np.load(root/'weights.npz',allow_pickle=False) as z:
                if set(z.files)!=set(expected):raise ValueError('Checkpoint keys mismatch.')
                for k in z.files:
                    if z[k].shape!=tuple(expected[k].shape) or not np.isfinite(z[k]).all():raise ValueError('Invalid checkpoint array.')
                net.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files})
            threshold=cfg['threshold']
        self.net=net.eval();self.threshold=threshold
    def probabilities(self,words):
        feats=encode(words);prob=np.zeros((len(words),4,3),dtype=np.float32);count=np.zeros(len(words))
        if not len(words):return prob
        with torch.inference_mode():
            for start,end in ranges(len(words)):
                x=torch.from_numpy(feats[start:end])[None];mask=torch.ones(x.shape[:2],dtype=torch.bool);p=self.net(x,mask)[0].softmax(-1).cpu().numpy();prob[start:end]+=p;count[start:end]+=1
        return prob/count[:,None,None]
    def extract(self,words,threshold=None):return decode_heads(words,self.probabilities(words),'tiny-transformer-ner',self.threshold if threshold is None else threshold)
