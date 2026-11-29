FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.models
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY *.py agent_config.yaml ./
COPY example_data ./example_data

# Bake the embeddings model into the image so the container runs fully offline.
RUN python -c "from embeddings_index import EmbeddingsIndex; import yaml; c=yaml.safe_load(open('agent_config.yaml')); EmbeddingsIndex(c['embeddings']['model_name'], cache_dir=c['embeddings']['cache_dir']).load_model()"

RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
