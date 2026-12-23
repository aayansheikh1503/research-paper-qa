FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the embedding and re-ranking models into the image so the container starts offline.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
COPY paperqa/ paperqa/
COPY scripts/ scripts/
COPY data/ data/
# Build the index for the 10 evaluation papers at image build time.
RUN python scripts/download_papers.py && python scripts/build_index.py
EXPOSE 8000
CMD ["uvicorn", "paperqa.api:app", "--host", "0.0.0.0", "--port", "8000"]
