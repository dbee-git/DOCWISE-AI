"""Local-only FastAPI service. Documents stay in memory for one request."""
from pathlib import Path
import os,json,threading,time
from fastapi import FastAPI,UploadFile,File,Form,HTTPException,Request
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .document import parse,flatten,MAX_BYTES
from .extraction import baseline
from .fusion import combine
from .linear import Linear
from .real_hashed import RealHashed
from .address import suggest
from scripts.compare_hybrid import hybrid
ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title='DOCWISE AI',version='3.0.0')
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
lock=threading.BoundedSemaphore(1)
linear=Linear(ROOT/'models/synthetic-linear.json')
real_hashed=RealHashed(ROOT/'models/real-hashed')
hybrid_policy=json.loads((ROOT/'reports/hybrid-experiment.json').read_text())['policy']
transformer=None
neural=None
if os.getenv('DOCWISE_NEURAL'):
    from .neural import Neural
    neural=Neural(Path(os.environ['DOCWISE_NEURAL']))
if os.getenv('DOCWISE_TRANSFORMER'):
    from .transformer import Transformer
    p=Path(os.environ['DOCWISE_TRANSFORMER']);threshold=json.loads((p/'threshold.json').read_text())['threshold'];transformer=Transformer(p,threshold)
@app.middleware('http')
async def guard(request:Request,call_next):
    if request.method=='POST':
        origin=request.headers.get('origin');host=request.headers.get('host')
        if origin and origin not in ('http://'+str(host),'https://'+str(host)):return JSONResponse({'detail':'Cross-origin uploads are blocked.'},403)
        size=request.headers.get('content-length')
        if size and (not size.isdigit() or int(size)>MAX_BYTES+65536):return JSONResponse({'detail':'Upload exceeds 10 MB.'},413)
    response=await call_next(request);response.headers['Cache-Control']='no-store';response.headers['X-Content-Type-Options']='nosniff';response.headers['Referrer-Policy']='no-referrer';response.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' data:; script-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    return response
@app.get('/')
def home():return FileResponse(ROOT/'static/index.html')
@app.get('/api/status')
def status():return {'version':'3.0.0','engines':['rules','linear','hybrid','real-hashed']+(['neural'] if neural else [])+(['transformer','transformer-rules'] if transformer else []),'linear_training':'synthetic only','storage':'none'}
@app.get('/api/evaluation')
def evaluation():
    o=json.loads((ROOT/'reports/synthetic-evaluation.json').read_text());return {k:v for k,v in o.items() if k not in ('baseline','linear_ner')}|{k:{kk:vv for kk,vv in o[k].items() if kk!='predictions'} for k in ('baseline','linear_ner')}
@app.get('/api/research-report')
def research_report():
    r=json.loads((ROOT/'reports/neural-evaluation.json').read_text());return {'neural':{k:v for k,v in r.items() if k not in ('baseline','transformer')},'metrics':{k:{kk:vv for kk,vv in r[k].items() if kk!='predictions'} for k in ('baseline','transformer')},'source_audit':json.loads((ROOT/'reports/sroie-source-audit.json').read_text()),'real_data':json.loads((ROOT/'reports/sroie-hashed-evaluation.json').read_text()),'distilbert':json.loads((ROOT/'reports/distilbert-evaluation.json').read_text())}
@app.get('/api/sample')
def sample():return FileResponse(ROOT/'samples/example.pdf',media_type='application/pdf')
@app.post('/api/extract')
def extract(file:UploadFile=File(...),engine:str=Form('rules'),force_ocr:bool=Form(False)):
    if engine not in status()['engines']:raise HTTPException(422,'Requested engine unavailable.')
    if not lock.acquire(blocking=False):raise HTTPException(429,'Another document is being processed.')
    try:
        data=file.file.read(MAX_BYTES+1);start=time.perf_counter();pages=parse(data,file.filename or '',force_ocr);words=flatten(pages)
        model={'rules':baseline,'linear':linear.extract,'hybrid':lambda w:hybrid(w,linear,hybrid_policy),'transformer':transformer.extract if transformer else None,'transformer-rules':lambda w:combine(baseline(w),transformer.extract(w)),'neural':neural.extract if neural else None,'real-hashed':real_hashed.extract}[engine];fields=model(words)
        suggest(words, fields)
        return dict(engine=engine,filename=Path(file.filename or 'document').name,fields=fields,pages=[p.public() for p in pages],word_count=len(words),elapsed_ms=round((time.perf_counter()-start)*1000),warnings=['Review every extracted field. Model scores are not calibrated probabilities of correctness.']+(['The selected learned component is trained on synthetic receipts only.'] if engine in ('linear','hybrid','neural') else [])+(['SROIE research classifier: weak address results and limited unseen-vendor generalization; not validated on real OCR.'] if engine=='real-hashed' else [])+(['Exploratory transformer/rules fusion; disagreements require review. No independent fusion benchmark yet.'] if engine=='transformer-rules' else [])+(['No readable text found.'] if not words else []))
    except ValueError as e:raise HTTPException(422,str(e)) from e
    finally:file.file.close();lock.release()
