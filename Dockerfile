FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY appy.py engine.py catalog_data.py ./
COPY data/fashionclip_embeddings.npz ./data/fashionclip_embeddings.npz

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "appy:app", "--host", "0.0.0.0", "--port", "8000"]
