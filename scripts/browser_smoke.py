"""Run with app listening on localhost; use CHROMIUM_PATH for system Chromium."""
import os,json
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),args=['--no-sandbox']);page=b.new_page(viewport={'width':1440,'height':1080},accept_downloads=True);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    if os.getenv('DOCWISE_IN_PROCESS'):
        import base64,re
        from fastapi.testclient import TestClient
        from docwise.api import app
        c=TestClient(app)
        def request(path,method,upload):
            if upload:
                resp=c.post(path,files={'file':(upload['name'],base64.b64decode(upload['bytes']),upload['mime'])},data=upload['fields'])
            else:resp=c.request(method,path)
            return {'status':resp.status_code,'body':base64.b64encode(resp.content).decode(),'type':resp.headers.get('content-type','application/octet-stream')}
        page.expose_function('backendRequest',request)
        html=Path('static/index.html').read_text();html=re.sub(r'<link rel="stylesheet"[^>]+>','',html);html=re.sub(r'<script[^>]+></script>','',html);page.set_content(html);page.add_style_tag(content=Path('static/style.css').read_text())
        page.evaluate("""()=>{window.fetch=async(path,options={})=>{let upload=null;if(options.body instanceof FormData){let f=options.body.get('file');let bytes=new Uint8Array(await f.arrayBuffer());let s='';for(let x of bytes)s+=String.fromCharCode(x);upload={name:f.name,mime:f.type,bytes:btoa(s),fields:Object.fromEntries([...options.body.entries()].filter(([k])=>k!=='file'))}}let r=await backendRequest(path,options.method||'GET',upload);return new Response(Uint8Array.from(atob(r.body),c=>c.charCodeAt(0)),{status:r.status,headers:{'Content-Type':r.type}})}}""")
        page.add_script_tag(content=Path('static/app.js').read_text())
    else:page.goto('http://127.0.0.1:8765/')
    page.get_by_role('button',name='Try a sample receipt').click();page.wait_for_selector('.field input[type=text]');assert page.get_by_label('total extracted value').input_value()=='88.00';assert page.get_by_role('button',name='Export JSON').is_disabled();page.get_by_role('button',name='Locate: 88.00').click();assert page.locator('.highlight').count()>0
    for box in page.get_by_role('checkbox',name='Reviewed (including blank if absent)').all():box.check()
    assert page.get_by_role('button',name='Export JSON').is_enabled();page.get_by_label('total extracted value').fill('90.00');assert page.get_by_role('button',name='Export JSON').is_disabled();page.get_by_role('checkbox',name='Reviewed (including blank if absent)').last.check()
    with page.expect_download() as d:page.get_by_role('button',name='Export JSON').click()
    j=json.loads(Path(d.value.path()).read_text());assert j['fields']['total']['value']=='90.00' and j['fields']['total']['changed']
    with page.expect_download() as d:page.get_by_role('button',name='Export CSV').click()
    assert '90.00' in Path(d.value.path()).read_text();page.get_by_label('total extracted value').fill('88.00');page.get_by_role('checkbox',name='Reviewed (including blank if absent)').last.check()
    page.screenshot(path='reports/workspace.png',full_page=True);
    page.locator('#engine').select_option('hybrid');page.get_by_role('button',name='Try a sample receipt').click();page.wait_for_function("document.getElementById('filename').textContent.includes(' · hybrid')");assert page.get_by_label('total extracted value').input_value()=='88.00'
    page.locator('#engine').select_option('rules');page.locator('.paste summary').click();page.locator('#pasteText').fill('Merchant: Paste Shop\nAddress: 1 Example Lane\nDate: 14/12/2026\nGrand Total 33.00');page.get_by_role('button',name='Extract pasted text').click();page.wait_for_function("document.getElementById('filename').textContent.includes('pasted-receipt.txt')");assert page.get_by_label('company extracted value').input_value()=='Paste Shop';assert page.get_by_label('total extracted value').input_value()=='33.00';page.get_by_role('button',name='Locate: 33.00').click();assert page.locator('#sourceText mark').count()>0
    page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth');page.get_by_role('button',name='Clear',exact=True).click();assert page.get_by_role('button',name='Export JSON').is_disabled();assert not errors,errors;b.close()
print('Browser smoke passed: sample, evidence, review gating, correction, JSON/CSV downloads, selected engine, pasted text, mobile, clear.')
