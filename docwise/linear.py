"""Contextual BIO token classifier; JSON model artifact, no executable pickle."""
import json, re
from pathlib import Path
import numpy as np
from .extraction import LABELS,decode,line_groups

def shape(t):
    return re.sub(r'([aAd])\1+',r'\1',''.join('d' if c.isdigit() else 'A' if c.isupper() else 'a' if c.islower() else c for c in t))
def features(words):
    groups=line_groups(words); contexts={}
    for j,g in enumerate(groups):
        for k,i in enumerate(g): contexts[i]=(j,k,len(g))
    for i,w in enumerate(words):
        t=w.text.casefold(); j,k,n=contexts[i]; s=shape(w.text)
        f={'bias':1,'shape='+s:1,'token='+t:1,'prefix='+t[:3]:1,'suffix='+t[-3:]:1,'linepos='+str(min(j,6)):1,'tokenpos='+str(min(k,5)):1,'last='+str(k==n-1):1,'length='+str(min(len(t)//3,5)):1,'pagefirst='+str(w.page==1):1}
        for delta in (-3,-2,-1,1,2,3):
            z=i+delta
            if 0<=z<len(words) and words[z].page==w.page:
                u=words[z]; p=str(delta); f[p+'word='+u.text.casefold()]=1;f[p+'shape='+shape(u.text)]=1;f[p+'same_line='+str(u.line==w.line)]=1
        if w.box: f['vertical='+str(min(9,int(w.box[1]*10)))]=1
        yield f

def train(rows,path,threshold=.45):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from .document import Word
    xs=[];ys=[]
    for r in rows:
        ws=[Word(**w) for w in r['words']];xs.extend(features(ws));ys.extend(r['tags'])
    v=DictVectorizer(); X=v.fit_transform(xs)
    m=LogisticRegression(max_iter=400,C=2,random_state=17,class_weight='balanced').fit(X,ys)
    obj=dict(format=1,classes=m.classes_.tolist(),vocab=v.vocabulary_,weights=m.coef_.round(7).tolist(),bias=m.intercept_.round(7).tolist(),threshold=threshold)
    Path(path).parent.mkdir(parents=True,exist_ok=True);Path(path).write_text(json.dumps(obj,separators=(',',':')))
    return len(ys),X.shape[1]
class Linear:
    def __init__(self,path):
        a=json.loads(Path(path).read_text()); self.classes=a['classes'];self.vocab=a['vocab'];self.w=np.asarray(a['weights']);self.b=np.asarray(a['bias']);self.threshold=float(a['threshold'])
        if a['format']!=1 or not set(self.classes)<=set(LABELS) or self.w.shape!=(len(self.classes),len(self.vocab)) or self.b.shape!=(len(self.classes),) or not np.isfinite(self.w).all(): raise ValueError('Invalid linear model artifact.')
    def predict(self,words):
        tags=[];scores=[]
        for f in features(words):
            ids=[self.vocab[k] for k in f if k in self.vocab];z=self.b+self.w[:,ids].sum(axis=1);p=np.exp(z-z.max());p/=p.sum();i=int(p.argmax());tags.append(self.classes[i]);scores.append(float(p[i]))
        return tags,scores
    def extract(self,words,threshold=None):
        return decode(words,*self.predict(words),'linear-ner',self.threshold if threshold is None else threshold)
