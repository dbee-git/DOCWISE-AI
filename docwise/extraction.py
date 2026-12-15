"""Entity spans, conservative baseline, and explicit provenance."""
from collections import defaultdict
from dataclasses import asdict
import re, unicodedata
from .document import Word
FIELDS=('company','address','date','total')
LABELS=['O']+[f'{p}-{f}' for f in FIELDS for p in ('B','I')]
DATE=re.compile(r'\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\b')
AMOUNT=re.compile(r'(?<![\d.])\d[\d,]*\.\d{2}(?!\d)')
TOTAL=re.compile(r'^(?:grand\s+total|amount\s+due|total\s+payable|net\s+total|total(?:\s+amount)?|balance\s+due)\b',re.I)
def normalize(field,value):
    if value is None:return None
    s=unicodedata.normalize('NFKC',str(value)).strip().casefold(); s=re.sub(r'\s+',' ',s)
    if field=='total': s=re.sub(r'^(?:rm|myr|usd|inr|rs\.?|[$₹])\s*','',s).replace(',','')
    return s

def line_groups(words):
    groups=[]
    for i,w in enumerate(words):
        if not groups or (words[groups[-1][0]].page,words[groups[-1][0]].line)!=(w.page,w.line): groups.append([])
        groups[-1].append(i)
    return groups

def span(words,ids,source,score=None,value=None):
    return dict(value=value if value is not None else ' '.join(words[i].text for i in ids),status='candidate',source=source,score=score,
                evidence=[dict(index=i,**asdict(words[i])) for i in ids])

def resolve(field,candidates):
    if not candidates:return dict(value=None,status='missing',source=None,score=None,evidence=[],alternatives=[])
    best=candidates[0]; tied=[x for x in candidates if abs((x['score'] or 0)-(best['score'] or 0))<1e-7]
    if len({normalize(field,x['value']) for x in tied})>1:
        return dict(value=None,status='ambiguous',source=best['source'],score=None,evidence=[],alternatives=candidates[:5])
    return best|dict(status='review',alternatives=[x for x in candidates[1:5] if normalize(field,x['value'])!=normalize(field,best['value'])])

def baseline(words):
    out=defaultdict(list); groups=line_groups(words)
    def add(f,idx,rank,val=None):
        if idx: out[f].append(span(words,idx,'rules',float(rank),val))
    def char_ids(ids,start,end):
        pos=0; found=[]
        for i in ids:
            n=len(words[i].text)
            if pos<end and pos+n>start:found.append(i)
            pos+=n+1
        return found
    for j,ids in enumerate(groups):
        t=' '.join(words[i].text for i in ids)
        for f,pattern in [('company',r'^(?:company|merchant|seller|vendor)\s*[:#]\s*(.+)$'),('address',r'^(?:address|seller address|merchant address)\s*[:#]\s*(.+)$')]:
            m=re.match(pattern,t,re.I)
            if m:add(f,char_ids(ids,*m.span(1)),3,m.group(1))
        if j<3 and words[ids[0]].page==1 and re.search('[A-Za-z]{2,}',t) and not re.match(r'^(?:tax\s+)?(?:invoice|receipt|bill|date|address|tel|phone|total|cash|thank|www\.|https?://)\b',t,re.I) and ':' not in t:
            if not out['company']:add('company',ids,1)
        m=DATE.search(t)
        if m and not re.search(r'\b(?:due|expiry|delivery|expiration)\b',t,re.I):add('date',char_ids(ids,*m.span()),3 if re.match(r'^(?:invoice\s+date|receipt\s+date|date)\b',t,re.I) else 1,m.group())
        m=TOTAL.match(t)
        if m and not re.search(r'\b(?:tax|items|qty|quantity|discount|saving|rounding)\b',t[m.end():],re.I):
            matches=list(AMOUNT.finditer(t,m.end())); a=ids
            if not matches and j+1<len(groups) and words[groups[j+1][0]].page==words[ids[0]].page:
                s=' '.join(words[i].text for i in groups[j+1]); mm=AMOUNT.search(s)
                if mm and re.fullmatch(r'(?:RM|USD|INR|MYR|Rs\.?|[$₹])?\s*\d[\d,]*\.\d{2}',s,re.I):matches=[mm];a=groups[j+1]
            if len(matches)==1:
                v=matches[0];add('total',char_ids(a,*v.span()),3 if re.match(r'^(?:grand|amount|net|balance|total\s+payable)',t,re.I) else 2,v.group())
    return {f:resolve(f,sorted(out[f],key=lambda x:-x['score'])) for f in FIELDS}

def decode(words,tags,scores,source,threshold):
    if len(words)!=len(tags) or len(tags)!=len(scores): raise ValueError('Tag alignment mismatch.')
    runs=[]; current=[]; field=None
    def flush():
        nonlocal current,field
        if current:
            confidence=sum(scores[i] for i in current)/len(current)
            if confidence>=threshold:
                runs.append((field,span(words,current,source,round(confidence,6))))
        current=[];field=None
    for i,t in enumerate(tags):
        if t=='O' or t not in LABELS:flush();continue
        kind,f=t.split('-',1)
        if kind=='B' or f!=field or (current and words[i].page!=words[current[-1]].page):flush()
        field=f;current.append(i)
    flush(); out=defaultdict(list)
    for f,c in runs:
        # Validate typed values; never fabricate absent numbers or dates.
        if f=='date' and not DATE.fullmatch(c['value']):continue
        if f=='total':
            m=AMOUNT.search(c['value']);
            if not m or len(AMOUNT.findall(c['value']))!=1:continue
            c['value']=m.group()
        out[f].append(c)
    result={}
    for f in FIELDS:
        rows=sorted(out[f],key=lambda x:-x['score'])
        # Near tied competing predictions require review rather than selecting silently.
        if len(rows)>1 and rows[0]['score']-rows[1]['score']<.07 and normalize(f,rows[0]['value'])!=normalize(f,rows[1]['value']):
            rows[1]=rows[1]|{'score':rows[0]['score']}
        result[f]=resolve(f,rows)
    return result
