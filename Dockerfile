FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-eng && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY docwise/ docwise/
COPY scripts/compare_hybrid.py scripts/
COPY static/ static/
COPY models/synthetic-linear.json models/
COPY models/real-hashed/ models/real-hashed/
COPY reports/*.json reports/
COPY samples/example.pdf samples/

USER 10001:10001

RUN python -c "from docwise.api import app"

EXPOSE 8765

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s \
CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/status', timeout=3)"

CMD ["python","-m","uvicorn","docwise.api:app","--host","0.0.0.0","--port","8765","--no-access-log"]
