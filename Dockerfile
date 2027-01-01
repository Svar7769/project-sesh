# Project Sesh. The models are not inside the image: they come in from ./models when it starts
FROM python:3.10-slim
RUN pip install --no-cache-dir uv
WORKDIR /sesh
# the packages first: they only install again when pyproject.toml changes
COPY pyproject.toml .
RUN uv pip install --system --no-cache -r pyproject.toml
COPY app app
ENV SESH_MODELS=/models SESH_DATA=/data HOST=0.0.0.0 PORT=8000 HOME=/tmp TRITON_CACHE_DIR=/tmp/triton \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=120s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/version', timeout=5)"
CMD ["python", "app/app.py"]
