# ReelShift local demo container: fictional fixture only. No MovieLens data enters the image;
# the fixture models are trained during the build (CPU, about a minute).
#   docker build -t reelshift-demo .   &&   docker run --rm -p 8765:8765 reelshift-demo

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/index.html web/vite.config.ts web/tsconfig.json ./
COPY web/src ./src
RUN npm run build

FROM python:3.12-slim AS app
COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY configs ./configs
COPY fixtures ./fixtures
COPY reports ./reports
RUN .venv/bin/python -m reelshift prepare --data fixture \
 && .venv/bin/python -m reelshift train --data fixture \
 && .venv/bin/python -m reelshift ranker --data fixture \
 && .venv/bin/python -m reelshift release --data fixture
COPY --from=web /web/dist ./web/dist
RUN useradd --create-home reelshift && chown -R reelshift /app/local
USER reelshift
ENV PORT=8765
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/health/ready').status==200 else 1)"
CMD [".venv/bin/python", "-m", "reelshift", "serve", "--data", "fixture", "--host", "0.0.0.0"]
