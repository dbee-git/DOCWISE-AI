from fastapi.testclient import TestClient
from docwise import api
from docwise.document import text_words
from docwise.extraction import FIELDS,baseline,span,resolve
from docwise.fusion import combine
from pathlib import Path

def model_fields(w):
    out=baseline([])
    for f in ('date','total'):
        r=baseline(w)[f]
        out[f]={**r,'source':'distilbert-ner','score':.9} if r['value'] else r
    return out

def test_fusion_fallback_and_agreement():
    w=text_words('Merchant: Example Market\nAddress: 42 Example Road\nDate: 14/12/2026\nGrand Total 88.00')
    r=combine(baseline(w),model_fields(w));assert all(r[f]['value'] for f in FIELDS)
    assert r['company']['fusion']=='rules fallback' and r['company']['source']=='rules'
    assert r['total']['fusion']=='agreement' and r['total']['source']=='distilbert-ner'
    assert r['total']['evidence']

def test_fusion_conflicts_abstain():
    w=text_words('Grand Total 88.00\nTax 8.00');r=baseline(w);m=baseline([])
    m['total']=resolve('total',[span(w,[4],'distilbert-ner',.99)])
    v=combine(r,m)['total'];assert v['value'] is None and v['status']=='ambiguous';assert {c['value'] for c in v['alternatives']}=={'88.00','8.00'}
    assert all(c['evidence'] for c in v['alternatives'])

def test_fusion_existing_ambiguity_not_overridden():
    w=text_words('Grand Total 88.00\nGrand Total 99.00');r=baseline(w);m=baseline([])
    m['total']=resolve('total',[span(w,[2],'distilbert-ner',.99)])
    v=combine(r,m)['total'];assert v['status']=='ambiguous' and v['value'] is None

def test_fusion_missing_and_transformer_only():
    w=text_words('Market A');m=baseline([]);m['company']=resolve('company',[span(w,[0,1],'distilbert-ner',.95)])
    r=combine(baseline([]),m);assert r['company']['fusion']=='transformer only';assert r['address']['fusion']=='missing'

def test_fusion_api_mock_checkpoint(monkeypatch):
    class Model:
        def extract(self,w):return model_fields(w)
    monkeypatch.setattr(api,'transformer',Model());c=TestClient(api.app)
    assert 'transformer-rules' in c.get('/api/status').json()['engines']
    r=c.post('/api/extract',files={'file':('test.txt',b'Merchant: Example Market\nDate: 14/12/2026\nTotal 88.00')},data={'engine':'transformer-rules'})
    assert r.status_code==200 and r.json()['engine']=='transformer-rules' and r.json()['fields']['company']['fusion']=='rules fallback'

def test_fusion_unavailable(monkeypatch):
    monkeypatch.setattr(api,'transformer',None);c=TestClient(api.app)
    assert 'transformer-rules' not in c.get('/api/status').json()['engines']
    assert c.post('/api/extract',files={'file':('a.txt',b'Market A')},data={'engine':'transformer-rules'}).status_code==422

def test_distilbert_report():
    r=TestClient(api.app).get('/api/research-report').json()['distilbert'];assert r['transformer']['micro']['correct']==797 and r['baseline']['micro']['correct']==686
