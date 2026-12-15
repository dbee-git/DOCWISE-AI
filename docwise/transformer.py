"""Optional local DistilBERT token classification with independent BIO field heads."""
from .extraction import LABELS,FIELDS,decode
from .partial import HEAD_LABELS,decode_heads

def windows(tokenizer,words,max_length=256,overlap=24):
    if not words:return
    sizes=[max(1,len(tokenizer(w.text,add_special_tokens=False)['input_ids'])) for w in words]
    budget=max_length-tokenizer.num_special_tokens_to_add(False);start=0
    while start<len(words):
        end=start;used=0
        while end<len(words) and used+sizes[end]<=budget:used+=sizes[end];end+=1
        if end==start:raise ValueError('A single word exceeds the tokenizer window.')
        enc=tokenizer([w.text for w in words[start:end]],is_split_into_words=True,truncation=False,add_special_tokens=True)
        if len(enc['input_ids'])>max_length:raise ValueError('Tokenizer alignment exceeded window.')
        yield start,end,enc
        if end==len(words):break
        start=max(start+1,end-overlap)

def align_subwords(enc,tags,start):
    out=[];prev=None
    for w in enc.word_ids():
        out.append(-100 if w is None or w==prev else LABELS.index(tags[start+w]));prev=w
    return out

class Transformer:
    def __init__(self,path,threshold=.55,device='cpu'):
        import torch
        from transformers import AutoTokenizer,AutoModelForTokenClassification
        self.torch=torch;self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True);self.model=AutoModelForTokenClassification.from_pretrained(path,local_files_only=True,use_safetensors=True).to(device).eval();self.threshold=threshold;self.device=device
        if [self.model.config.id2label[i] for i in range(len(HEAD_LABELS))]!=HEAD_LABELS:raise ValueError('Checkpoint label map does not match DOCWISE v2.')
    def probabilities(self,words):
        import numpy as np
        probs=np.zeros((len(words),len(FIELDS),3));counts=np.zeros(len(words))
        with self.torch.inference_mode():
            for start,end,enc in windows(self.tok,words):
                inp={k:self.torch.tensor([v],device=self.device) for k,v in enc.items()};p=self.model(**inp).logits[0].reshape(-1,len(FIELDS),3).softmax(-1).cpu().numpy();prev=None
                for i,w in enumerate(enc.word_ids()):
                    if w is not None and w!=prev:probs[start+w]+=p[i];counts[start+w]+=1
                    prev=w
        if not len(words):return probs
        if (counts==0).any():raise ValueError('Unmapped token in inference.')
        return probs/counts[:,None,None]
    def extract(self,words,threshold=None):return decode_heads(words,self.probabilities(words),'distilbert-ner',self.threshold if threshold is None else threshold)
