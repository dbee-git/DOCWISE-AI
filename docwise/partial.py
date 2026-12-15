"""Independent BIO heads: uncertainty for one field must not become false O labels.
A known field is supervised even when another field cannot be aligned.
"""
from .extraction import FIELDS, decode
HEAD_LABELS=[f'{f}:{tag}' for f in FIELDS for tag in ('O','B','I')]

def field_targets(row):
    issues=row.get('alignment_issues',{})
    # Explicitly missing gold is a known negative in synthetic data. In real annotations
    # a missing gold value is not necessarily a negative; the adapter marks it unknown.
    return [[-100 if f in issues else 1 if t=='B-'+f else 2 if t=='I-'+f else 0 for f in FIELDS] for t in row['tags']]

def aligned_targets(enc, targets, start):
    prev=None; out=[]
    for i in enc.word_ids():
        out.append([-100]*len(FIELDS) if i is None or i==prev else targets[start+i]);prev=i
    return out

def decode_heads(words, probs, source, threshold):
    import numpy as np
    a=np.asarray(probs)
    if a.shape != (len(words), len(FIELDS), 3):raise ValueError('Field-head prediction alignment mismatch.')
    result={}
    for k,f in enumerate(FIELDS):
        p=a[:,k,:];tags=[('O','B-'+f,'I-'+f)[i] for i in p.argmax(1)]
        result[f]=decode(words,tags,p.max(1).tolist(),source,threshold)[f]
    return result

def partial_loss(logits,targets,weights=None):
    import torch
    from torch.nn import functional as F
    logits=logits.reshape(*targets.shape,3)
    # Avoid NaN when a whole minibatch has no valid labels.
    if not (targets!=-100).any():return logits.sum()*0
    return F.cross_entropy(logits.reshape(-1,3),targets.reshape(-1),ignore_index=-100,weight=weights)
