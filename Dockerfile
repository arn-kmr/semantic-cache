# Stage 1: install packages and download the models.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /srv

# Copied before our code: Docker repeats a step only if its files have changed, so a code
# change does not install everything again.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups

# The models become part of the image, so the server starts fast and without internet.
COPY app/config.py app/
COPY app/embeddings app/embeddings
COPY app/cache/verifier.py app/cache/
RUN .venv/bin/python -c "from app.config import get_settings; \
from app.embeddings.service import Embedder; \
from app.cache.verifier import Verifier; \
s = get_settings(); \
Embedder(s.embedding_model, s.embedding_cache_dir); \
Verifier(s.verifier_model, s.embedding_cache_dir)"

# Stage 2: the final image, without the build tools.
FROM python:3.12-slim
# Not root: if somebody breaks into the app, they cannot change the system.
RUN useradd --create-home app
WORKDIR /srv
COPY --from=build --chown=app /srv/.venv .venv
COPY --from=build --chown=app /srv/models models
COPY app app
USER app
ENV PATH="/srv/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --start-interval=2s \
  CMD python -c "import os, urllib.request as r; r.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health')"
# Hosting services choose the port and pass it in PORT. exec lets the server receive the
# stop signal, so it can finish running requests.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
