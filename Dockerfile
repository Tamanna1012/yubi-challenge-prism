# PRISM -- reproducible container. Default command runs the full benchmark.
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

RUN useradd --create-home prism && mkdir -p /app/output && chown -R prism /app
USER prism

ENTRYPOINT ["python", "-m", "prism"]
CMD ["run", "--out", "/app/output"]
