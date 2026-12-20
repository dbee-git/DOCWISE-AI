FROM python:3.11-slim AS runtime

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
COPY models/address.json models/
COPY models/synthetic-linear.json models/
COPY models/real-hashed/ models/real-hashed/
COPY reports/*.json reports/
COPY samples/example.pdf samples/

USER 10001:10001

RUN python -c "from docwise.api import app"

EXPOSE 8765

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s \
CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/status', timeout=3)"

CMD ["sh", "-c", "if [ \"$DOCWISE_DEMO\" = \"1\" ] || [ -n \"$RENDER_EXTERNAL_HOSTNAME\" ]; then APP=docwise.demo:app; else APP=docwise.api:app; fi; exec python -m uvicorn $APP --host 0.0.0.0 --port ${PORT:-8765} --no-access-log"]


FROM runtime AS transformer

USER root

RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 300 --retries 10 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu

RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 300 --retries 10 'transformers>=4.48,<5' 'safetensors>=0.4,<1' 'huggingface-hub>=0.28,<1'

ENV HF_HUB_OFFLINE=1
ENV TOKENIZERS_PARALLELISM=false
ENV HF_HOME=/tmp/huggingface

USER 10001:10001

RUN python -c "import torch, transformers; print(torch.__version__); assert torch.version.cuda is None"

FROM runtime AS default
