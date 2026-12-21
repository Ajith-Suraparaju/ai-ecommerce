FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

COPY src ./src
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY scripts ./scripts
COPY data/knowledge ./data/knowledge

# /home/app/.cache must exist and belong to "app" BEFORE the volume is mounted there,
# otherwise Docker creates it owned by root and the embedding model can't be downloaded.
RUN useradd -m app && mkdir -p /app/artifacts /home/app/.cache/huggingface \
 && chown -R app /app /home/app/.cache
ENV HF_HOME=/home/app/.cache/huggingface
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "ecomai.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
