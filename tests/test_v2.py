import json,importlib.util,hashlib
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from docwise.api import app,ROOT
from docwise.document import text_words
from docwise.real_hashed import RealHashed,features
from docwise.partial import field_targets,aligned_targets,decode_heads,partial_loss
from scripts.prepare_sroie import convert
client=TestClient(app)

def test_real_probe():
    w=text_words('Example Market\nDate: 14/12/2026\nTotal 88.00');m=RealHashed(ROOT/'models/real-hashed')
    assert features(w,0)==[196,27,158,137,197,111,34,207,233,252,23,70,166,23,140,95,60,246]
    assert np.allclose(m.probabilities(w)[:,0,:],[[.33607629951611473,.5597830491856324,.10414065129825292],[.4620705532286547,.0004496104398627763,.5374798363314826],[.996748371365889,.0029020459478666855,.00034958268624440833],[.9911973218554055,.000002808063753630032,.008799870080840684],[.956703930710193,.04076174240509428,.0025343268847126538],[.9924210012605738,.0000044249099849100535,.007574573829441237]],atol=1e-9)
    assert {f:r['value'] for f,r in m.extract(w).items()}==dict(company='Example Market',address='Market',date=None,total=None)

def test_partial_unknown_mask():
    row={'tags':['B-company','I-company','O','B-date'],'alignment_issues':{'address':'missing alignment','total':'multiple alignments'}}
    y=field_targets(row);assert y==[[1,-100,0,-100],[2,-100,0,-100],[0,-100,0,-100],[0,-100,1,-100]]

def test_partial_subword_alignment():
    class Enc:
        def word_ids(self):return [None,0,0,1,None]
    y=aligned_targets(Enc(),[[1,-100,0,0],[2,-100,0,0]],0)
    assert y==[[-100]*4,[1,-100,0,0],[-100]*4,[2,-100,0,0],[-100]*4]

def test_real_missing_gold_mask_and_metadata():
    r=convert({'key':'fictional','image_size':{'width':100,'height':100},'words':['Example Market','Total 88.00','88.00'],'bboxes':[[0,0,99,20],[0,20,99,40],[0,40,99,60]],'entities':{'company':'Example Market','address':'Unseen address','date':None,'total':'88.00'}},'train',0)
    assert r['id']=='fictional';assert r['alignment_issues']=={'address':'missing alignment','date':'missing gold value','total':'multiple alignments'}
    assert all(x[1:]==[-100,-100,-100] for x in field_targets(r));assert r['words'][0]['box']==(0.,0.,.99,.2)

def test_real_engine_api():
    r=client.post('/api/extract',files={'file':('a.txt',b'Example Market\nDate: 14/12/2026\nTotal 88.00')},data={'engine':'real-hashed'})
    assert r.status_code==200 and r.json()['fields']['company']['value']=='Example Market';assert any('unseen-vendor' in x for x in r.json()['warnings'])

def test_report_privacy():
    r=client.get('/api/research-report').json();assert r['real_data']['model']['documents']==361;assert r['real_data']['model']['micro']['correct']==760;assert 'predictions' not in r['real_data']['model'];assert 'predictions' not in r['metrics']['transformer']

def test_real_bad_checkpoint(tmp_path):
    (tmp_path/'config.json').write_bytes((ROOT/'models/real-hashed/config.json').read_bytes());(tmp_path/'weights.bin').write_bytes(b'bad')
    with pytest.raises(ValueError):RealHashed(tmp_path)

def test_decode_heads_empty():
    r=decode_heads([],np.empty((0,4,3)),'test',.5);assert all(x['value'] is None for x in r.values())

@pytest.mark.skipif(importlib.util.find_spec('torch') is None,reason='optional neural research dependency')
def test_partial_loss_masks_gradients():
    import torch
    torch.set_num_threads(2)
    x=torch.zeros((1,2,4,3),requires_grad=True);y=torch.tensor([[[1,-100,0,-100],[2,-100,0,-100]]]);loss=partial_loss(x,y);loss.backward();assert torch.isfinite(loss);assert x.grad[:,:,1,:].abs().sum()==0 and x.grad[:,:,3,:].abs().sum()==0;assert x.grad[:,:,0,:].abs().sum()>0
    z=torch.zeros((1,1,4,3),requires_grad=True);loss=partial_loss(z,torch.full((1,1,4),-100));loss.backward();assert loss.item()==0 and z.grad.abs().sum()==0

@pytest.mark.skipif(importlib.util.find_spec('torch') is None,reason='optional neural research dependency')
def test_offline_transformer_checkpoint_and_windows():
    import torch
    from docwise.neural import Neural,ranges
    torch.set_num_threads(2);m=Neural(ROOT/'models/synthetic-transformer');w=text_words('Example Market\n'+'x '*270+'\nTotal 88.00');p=m.probabilities(w)
    assert p.shape==(len(w),4,3);assert np.isfinite(p).all();assert np.allclose(p.sum(-1),1,atol=1e-6);assert list(ranges(len(w)))[-1][1]==len(w);assert m.probabilities([]).shape==(0,4,3)
