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

RUN useradd -m app && mkdir -p /app/artifacts && chown -R app /app
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "ecomai.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
