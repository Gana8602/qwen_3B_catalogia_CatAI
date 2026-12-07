FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

ENV HF_HOME=/runpod-volume/huggingface-cache
ENV HF_HUB_CACHE=/runpod-volume/huggingface-cache/hub

COPY requirements.txt .
RUN pip install --no-cache-dir --ignore-installed cryptography && \
    pip install --no-cache-dir -r requirements.txt

COPY app_knowledge.json handler.py ./

CMD ["python", "-u", "handler.py"]
