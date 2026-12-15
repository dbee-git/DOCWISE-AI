"""Import pinned SROIE revision; align annotated fields to transcript tokens.
No network access at runtime; this is an explicit research-only download step.
"""
import argparse, json, hashlib, random, re
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from docwise.document import Word,normbox
from docwise.extraction import FIELDS
from docwise.evaluation import audit_splits,digest
from docwise.real_hashed import hash32

def canonical(s):return ''.join(c for c in str(s).lower() if c.isalnum())
def align(words,entities):
    tags=['O']*len(words);issues={};tokens=[canonical(w.text) for w in words]
    for f in FIELDS:
        goal=canonical(entities.get(f) or '')
        if not goal:
            if f in entities:issues[f]='missing gold value'
            continue
        # Match entire canonical value across adjacent transcript tokens; never guess an ambiguous span.
        hits=[]
        for i,t in enumerate(tokens):
            if not t:continue
            s=''
            for j in range(i,min(i+100,len(tokens))):
                s+=tokens[j]
                if s==goal and tokens[j]:hits.append((i,j+1));break
                if not goal.startswith(s):break
        if len(hits)!=1:issues[f]='missing alignment' if not hits else 'multiple alignments';continue
        i,j=hits[0]
        if any(t!='O' for t in tags[i:j]):issues[f]='overlapping entities';continue
        tags[i:j]=['B-'+f]+['I-'+f]*(j-i-1)
    return tags,issues

def convert(row,split,i,ocr=False):
    words=[]; image=row.get('image');size=row.get('image_size');w,h=image.size if image is not None else (size['width'],size['height'])
    if ocr:
        from docwise.document import ocr as read_ocr
        words=read_ocr(image,1)
    else:
        assert len(row['words'])==len(row['bboxes'])
        for j,(region,box) in enumerate(zip(row['words'],row['bboxes']),1):
            # Source annotations can cover whole lines, so all tokens share their region box.
            for t in region.split():words.append(Word(t,1,j,normbox(*box,w,h)))
    ents={f:row['entities'].get(f) or None for f in FIELDS};tags,issues=align(words,ents)
    return dict(id=str(row.get('key') or f'{split}-{i:05d}'),group=canonical(ents['company'] or '') or str(row.get('key') or f'{split}-{i:05d}'),words=[asdict(w) for w in words],tags=tags,entities=ents,alignment_issues=issues)

def main():
    p=argparse.ArgumentParser();p.add_argument('--revision',required=True,help='Dataset git SHA (or main to resolve and record SHA)');p.add_argument('--out',default='data/sroie');p.add_argument('--ocr-test',action='store_true');p.add_argument('--metadata-dir',help='Local GitHub train/test metadata.jsonl directory; transcript only');a=p.parse_args()
    repo='jsdnrs/ICDAR2019-SROIE'
    if a.metadata_dir:
        if a.ocr_test:raise ValueError('OCR requires original images, not metadata only.')
        if not re.fullmatch(r'[0-9a-f]{40}',a.revision):raise ValueError('Provide exact GitHub revision for local metadata.')
        sha=a.revision;root=Path(a.metadata_dir);ds={s:[json.loads(x) for x in (root/s/'metadata.jsonl').read_text().splitlines() if x.strip()] for s in ('train','test')}
    else:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        sha=HfApi().dataset_info(repo,revision=a.revision).sha;ds=load_dataset(repo,revision=sha)
    pool=[convert(r,'source-train',i) for i,r in enumerate(ds['train'])];test=[convert(r,'test',i) for i,r in enumerate(ds['test'])]
    # Vendor-group validation is drawn only from official training split; official test preserved.
    groups=sorted({r['group'] or r['id'] for r in pool},key=lambda g:(hash32('docwise-v2:'+g),g));val=set(groups[:max(1,len(groups)//5)])
    raw={'train':[r for r in pool if (r['group'] or r['id']) not in val],'validation':[r for r in pool if (r['group'] or r['id']) in val],'test':test}
    audit=audit_splits(raw);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);manifest={'dataset':repo,'source':'GitHub metadata' if a.metadata_dir else 'Hugging Face dataset','revision':sha,'mode':'annotated transcript','label_policy':'partial BIO; unknown fields masked','validation_policy':'20% vendor keys sorted by deterministic FNV hash; official test preserved','audit':audit,'splits':{}}
    for s,rs in raw.items():
        # Keep partial examples; unknown field heads are masked, not labelled O.
        kept=[r for r in rs if len(r['alignment_issues'])<len(FIELDS)] if s=='train' else rs
        f=out/(s+'.jsonl');f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept));manifest['splits'][s]={'raw':len(rs),'kept':len(kept),'issues':dict(Counter(k+': '+v for r in rs for k,v in r['alignment_issues'].items())),'sha256':digest(f)}
    if a.ocr_test:
        f=out/'ocr-test.jsonl';f.write_text(''.join(json.dumps(convert(r,'test',i,True),ensure_ascii=False)+'\n' for i,r in enumerate(ds['test'])));manifest['ocr_test_sha256']=digest(f)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
