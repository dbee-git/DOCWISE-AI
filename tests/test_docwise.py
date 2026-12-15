from pathlib import Path
import json,pytest,shutil
from fastapi.testclient import TestClient
from docwise.api import app,ROOT
from docwise.document import parse,flatten,text_words,Word
from docwise.extraction import baseline,decode
from docwise.evaluation import score,audit_splits
from docwise.linear import Linear
from scripts.synthetic import generate
from scripts.prepare_sroie import align
from docwise.transformer import align_subwords
client=TestClient(app)
def fields(t):return baseline(text_words(t))
def test_baseline_sample():
    a=fields((ROOT/'samples/example.txt').read_text());assert [a[f]['value'] for f in ('company','address','date','total')]==['Example Market','42 Example Road','14/12/2026','88.00']
def test_subtotal_not_total():assert fields('Subtotal 10.00\nTax 2.00')['total']['value'] is None
def test_due_date_excluded():assert fields('Due date 12/02/2026')['date']['value'] is None
def test_conflict():assert fields('Grand Total 10.00\nGrand Total 11.00')['total']['status']=='ambiguous'
def test_next_line_total():assert fields('Grand total\nRM 10.00')['total']['value']=='10.00'
def test_pdf():
    p=parse((ROOT/'samples/example.pdf').read_bytes(),'example.pdf');assert p[0].mode=='pdf-text';a=baseline(flatten(p));assert a['total']['value']=='88.00';assert all(0<=v<=1 for e in a['total']['evidence'] for v in e['box'])
@pytest.mark.skipif(not shutil.which('tesseract'),reason='OCR binary unavailable')
@pytest.mark.parametrize('name',['example.png','scanned-example.pdf'])
def test_ocr(name):
    p=parse((ROOT/'samples'/name).read_bytes(),name);assert p[0].mode=='ocr';assert baseline(flatten(p))['total']['value']=='88.00'
def test_force_ocr():
    if not shutil.which('tesseract'):pytest.skip('OCR unavailable')
    p=parse((ROOT/'samples/example.pdf').read_bytes(),'example.pdf',True);assert p[0].mode=='ocr'
@pytest.mark.parametrize('data,name',[(b'abc','x.pdf'),(b'abc','x.exe'),(b'','x.txt'),(b'\xff','x.txt'),(b'abc','x.png')])
def test_bad_file(data,name):
    with pytest.raises(ValueError):parse(data,name)
def test_api_upload():
    r=client.post('/api/extract',files={'file':('example.pdf',(ROOT/'samples/example.pdf').read_bytes(),'application/pdf')});assert r.status_code==200;assert r.json()['fields']['total']['value']=='88.00';assert r.headers['cache-control']=='no-store'
def test_api_invalid_engine():assert client.post('/api/extract',files={'file':('a.txt',b'hello')},data={'engine':'bad'}).status_code==422
def test_api_origin():assert client.post('/api/extract',files={'file':('a.txt',b'hello')},headers={'origin':'https://evil.example'}).status_code==403
def test_api_host():assert client.get('/api/status',headers={'host':'evil.example'}).status_code==400
def test_api_report():assert client.get('/api/evaluation').json()['scope']=='synthetic text-only'
def test_api_no_cloud():assert client.get('/api/status').json()['storage']=='none'
def test_align():
    w=text_words('Shop ABC\n42 Elm Road\nGrand Total 88.00');t,i=align(w,{'company':'Shop ABC','address':'42 Elm Road','total':'88.00'});assert not i;assert t[:2]==['B-company','I-company'];assert t[-1]=='B-total'
def test_align_ambiguous():
    _,i=align(text_words('88.00\n88.00'),{'total':'88.00'});assert i['total']=='multiple alignments'
def test_decode_untrusted_date():assert decode(text_words('hello'),['B-date'],[.99],'test',.5)['date']['value'] is None
def test_decode_low_score():assert decode(text_words('88.00'),['B-total'],[.2],'test',.5)['total']['value'] is None
def test_decode_page_boundary():
    w=[Word('A',1,1),Word('B',2,1)];assert decode(w,['B-company','I-company'],[.9,.9],'test',.5)['company']['status']=='ambiguous'
def test_model():
    m=Linear(ROOT/'models/synthetic-linear.json');w=text_words('Merchant: Example Market\nDate: 12/12/2026\nTotal 88.00');t,s=m.predict(w);assert len(t)==len(s)==len(w);assert all(0<=x<=1 for x in s)
def test_splits():
    s={k:generate(k,6,i) for i,k in enumerate(['train','validation','test'])};assert audit_splits(s)['cross_split_groups']==0
    with pytest.raises(ValueError):audit_splits({'train':s['train'],'test':s['train']})
def test_field_metric():
    w=[{'text':'Total','page':1,'line':1},{'text':'88.00','page':1,'line':1}];r=score([{'id':'1','words':w,'entities':{'total':'88.00'}}],baseline);assert r['micro']['f1']==1 and r['all_fields_exact']==1
def test_subword_mask():
    class E:
        def word_ids(self):return [None,0,0,1,None]
    assert align_subwords(E(),['B-company','I-company'],0)==[-100,1,-100,2,-100]
def test_upload_limit():assert client.post('/api/extract',files={'file':('a.txt',b'x')},headers={'content-length':'10070000'}).status_code==413
def test_hybrid_engine():
    r=client.post('/api/extract',files={'file':('example.txt',(ROOT/'samples/example.txt').read_bytes())},data={'engine':'hybrid'});assert r.status_code==200;assert r.json()['fields']['total']['value']=='88.00';assert any('synthetic' in w for w in r.json()['warnings'])
def test_no_source_for_missing():
    a=fields('Subtotal 88.00')['total'];assert a['value'] is None and a['evidence']==[]
