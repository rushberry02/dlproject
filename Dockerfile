FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    OMP_NUM_THREADS=2 \
    PORT=10000

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

COPY deployment/requirements.lock /app/deployment/requirements.lock
RUN pip install --only-binary=:all: -r /app/deployment/requirements.lock

COPY app.py prediction_service.py business_analytics.py dashboard_views.py data_pipeline.py /app/
COPY .streamlit/config.toml /app/.streamlit/config.toml
COPY deployment/start.py /app/deployment/start.py
COPY deployment/bundle/ /app/

USER appuser
EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','10000')+'/_stcore/health', timeout=4)"
CMD ["python", "deployment/start.py"]
