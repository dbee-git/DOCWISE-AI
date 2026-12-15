"""Download only pinned public annotation metadata, validate Git blob SHA-1.
No credentials; no source receipt images; raw files ignored by Git.
"""
import argparse,hashlib,urllib.request
from pathlib import Path
REV='77c4c11490e3c4179ee22f86611569c71c04b5f9'
BLOBS={'train':'a500bedfda808df55e454059dcf76fd6550df48c','test':'51acd866b34df01de9cad62ef843843f44cbb4f9'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='data/sroie-metadata');a=p.parse_args()
    for split,expected in BLOBS.items():
        url=f'https://raw.githubusercontent.com/jsdnrs/ICDAR2019-SROIE/{REV}/data/{split}/metadata.jsonl';dest=Path(a.out)/split/'metadata.jsonl'
        if dest.exists():buf=dest.read_bytes()
        else:
            req=urllib.request.Request(url,headers={'User-Agent':'DOCWISE-research/2.0'});
            with urllib.request.urlopen(req,timeout=60) as r:buf=r.read(5_000_001)
        actual=hashlib.sha1(f'blob {len(buf)}\0'.encode()+buf).hexdigest()
        if actual!=expected:raise ValueError(f'{split} Git blob hash mismatch: {actual}')
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(buf);print(split,len(buf),actual)
if __name__=='__main__':main()
