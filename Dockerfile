FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 JEEQGEN_DISABLE_RAG=1 JEEQGEN_HOST=0.0.0.0 JEEQGEN_PORT=7860
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN useradd -m -u 1000 app
COPY --chown=app:app . .
RUN mkdir -p /app/data && chown -R app:app /app/data
USER app
ENV JEEQGEN_DATA_DIR=/app/data
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:7860/healthz')"
CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "7860"]
