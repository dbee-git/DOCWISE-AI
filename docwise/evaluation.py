"""Field exact match, extraction precision/recall, coverage and error evidence."""
import json,hashlib
from pathlib import Path
from .extraction import FIELDS,normalize
from .document import Word

def read_rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def score(rows,extract):
    counts={f:dict(correct=0,predicted=0,expected=0,exact=0,ambiguous=0) for f in FIELDS};details=[];whole=0
    for r in rows:
        fields=extract([Word(**w) for w in r['words']]);ok=True;pred={}
        for f in FIELDS:
            a=fields[f];p=normalize(f,a['value']);g=normalize(f,r['entities'].get(f));c=counts[f]
            c['correct']+=p is not None and p==g;c['predicted']+=p is not None;c['expected']+=g is not None;c['exact']+=p==g;c['ambiguous']+=a['status']=='ambiguous';ok &= p==g
            pred[f]={'value':a['value'],'status':a['status']}
        whole+=ok;details.append({'id':r['id'],'gold':r['entities'],'predicted':pred,'all_correct':bool(ok)})
    def metrics(c):
        p=c['correct']/max(1,c['predicted']);r=c['correct']/max(1,c['expected']);return c|dict(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0)
    micro=metrics({k:sum(c[k] for c in counts.values()) for k in ('correct','predicted','expected','exact','ambiguous')})
    return dict(documents=len(rows),micro=micro,per_field={f:metrics(c) for f,c in counts.items()},all_fields_exact=whole/max(1,len(rows)),predictions=details)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def audit_splits(splits):
    seen={};groups={}
    for name,rows in splits.items():
        for r in rows:
            fingerprint=hashlib.sha256(' '.join(w['text'].casefold() for w in r['words']).encode()).hexdigest()
            if fingerprint in seen and seen[fingerprint]!=name:raise ValueError('Cross-split duplicate document text.')
            seen[fingerprint]=name
            if r.get('group'): groups.setdefault(r['group'].casefold(),set()).add(name)
    return {'unique_texts':len(seen),'cross_split_groups':sum(len(s)>1 for s in groups.values())}
