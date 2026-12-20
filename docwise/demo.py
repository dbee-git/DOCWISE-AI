import os
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware
from functools import lru_cache
from . import api

app = FastAPI(title="DOCWISE AI Demo", docs_url=None,
              redoc_url=None, openapi_url=None)

hosts = ["localhost", "127.0.0.1", "testserver"]
hostname = os.getenv("RENDER_EXTERNAL_HOSTNAME")
if hostname:
    hosts.append(hostname)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

@app.get("/")
def home():
    html = (api.ROOT/"static/index.html").read_text()
    html = html.replace("Local processing · No cloud API",
                        "Public demo · Sample receipt only")
    html = html.replace("Local-first research prototype",
                        "Cloud research demo")
    html = html.replace("</head>", """<style>
    .file, .paste, .check, #run {display:none!important}
    </style></head>""")
    html = html.replace(
        "PDF, images or TXT · 10 MB max · 12 PDF pages · English OCR.",
        "Select an engine and click Try a sample receipt."
    )
    html = html.replace(
        "Upload a document or open the sample.",
        "Click Try a sample receipt to begin."
    )
    html = html.replace(
        '<a href="/docs">API documentation</a>',
        '<a href="https://github.com/dbee-git/DOCWISE-AI" target="_blank" rel="noopener">View source code on GitHub ↗</a>'
    )
    return HTMLResponse(html)

@app.get("/static/style.css")
def css():
    return Response((api.ROOT/"static/style.css").read_text(),
                    media_type="text/css")

@app.get("/static/app.js")
def javascript():
    js = (api.ROOT/"static/app.js").read_text()
    js = js.replace("Processing locally…",
                    "Processing sample receipt…")
    old = "fetch('/api/extract',{method:'POST',body:fd})"
    new = "fetch('/api/demo?engine='+encodeURIComponent(engine))"
    if old not in js:
        raise HTTPException(500, "Demo UI needs updating")
    return Response(js.replace(old,new),
                    media_type="application/javascript")

@app.get("/api/status")
def status():
    return {**api.status(), "demo": True}

app.get("/api/sample")(api.sample)
app.get("/api/evaluation")(api.evaluation)
app.get("/api/research-report")(api.research_report)

@lru_cache(maxsize=4)
def run_sample(engine):
    with (api.ROOT/"samples/example.pdf").open("rb") as f:
        return api.extract(
            UploadFile(file=f, filename="example.pdf"),
            engine, False
        )

@app.get("/api/demo")
def demo(engine: str = "rules"):
    if engine not in ("rules","linear","hybrid","real-hashed"):
        raise HTTPException(400, "Invalid engine")
    return run_sample(engine)
