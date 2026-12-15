"""Portable quantized field-specific linear model trained on SROIE transcripts.
Training uses the public annotated metadata and masked BIO supervision, not OCR.
Runtime uses the same FNV-1a feature mapping as scripts/train_real.mjs.
"""
import json,re
from pathlib import Path
import numpy as np
from .extraction import FIELDS
from .partial import decode_heads

def hash32(s):
    h=2166136261
    for c in s:h=((h^ord(c))*16777619)&0xffffffff
    return h

def shape(s):
    return re.sub(r'([aAd])\1+',r'\1',re.sub('[a-z]','a',re.sub('[A-Z]','A',re.sub('[0-9]','d',s))))
def boolean(x):return 'true' if x else 'false'
def features(words,i,buckets=256):
    w=words[i];t=w.text.lower();g=w.line;l=len(words);prev=words[i-1] if i else None;nxt=words[i+1] if i+1<l else None
    # JavaScript UTF-16 slicing parity for text features (normally Latin text).
    b=t.encode('utf-16-le','surrogatepass');pref=b[:6].decode('utf-16-le','surrogatepass');suff=b[-6:].decode('utf-16-le','surrogatepass')
    f=['bias','t:'+t,'s:'+shape(w.text),'p:'+pref,'e:'+suff,'len:'+str(min(len(b)//2,15)),'line:'+str(min(g,8)),'relative:'+str(min(9,i*10//l)),'first:'+boolean(prev is None or prev.line!=g),'last:'+boolean(nxt is None or nxt.line!=g),'digit:'+boolean(bool(re.search('[0-9]',t))),'upper:'+boolean(bool(re.search('[A-Z]',w.text)) and not re.search('[a-z]',w.text))]
    for j in (-2,-1,1,2):
        if 0<=i+j<l:
            v=words[i+j];f.extend([str(j)+'t:'+v.text.lower(),str(j)+'s:'+shape(v.text),str(j)+'line:'+boolean(v.line==g)])
    return [hash32(x)%buckets for x in f]
class RealHashed:
    def __init__(self,path):
        path=Path(path);cfg=json.loads((path/'config.json').read_text());raw=(path/'weights.bin').read_bytes();h=2166136261
        for b in raw:h=((h^b)*16777619)&0xffffffff
        self.buckets=int(cfg['buckets']);scale=float(cfg['scale']);self.threshold=float(cfg['threshold'])
        if cfg['format']!=1 or tuple(cfg['fields'])!=FIELDS or self.buckets!=256 or not np.isfinite(scale) or scale<=0 or len(raw)!=12*self.buckets or h!=cfg['checksum_fnv1a'] or not 0<=self.threshold<=1:raise ValueError('Invalid real model checkpoint.')
        self.weights=np.frombuffer(raw,dtype=np.int8).reshape(4,3,self.buckets).astype(np.float64)*scale
    def probabilities(self,words):
        out=np.empty((len(words),4,3),dtype=np.float64)
        for i in range(len(words)):
            ids=features(words,i,self.buckets);z=self.weights[:,:,ids].sum(axis=-1);p=np.exp(z-z.max(axis=-1,keepdims=True));out[i]=p/p.sum(axis=-1,keepdims=True)
        return out
    def extract(self,words,threshold=None):return decode_heads(words,self.probabilities(words),'sroie-hashed-ner',self.threshold if threshold is None else threshold)
