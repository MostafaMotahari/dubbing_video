FROM python:3.12-slim-bookworm
COPY --from=denoland/deno:bin-2.9.9 /deno /usr/local/bin/deno
COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /usr/local/bin/uv
COPY --from=mwader/static-ffmpeg:9.1-1 /ffmpeg /ffprobe /usr/local/bin/

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --extra web --no-dev --no-install-project --no-cache
COPY README.md ./
COPY src ./src
RUN uv sync --locked --extra web --no-dev --no-editable --no-cache \
    && useradd --create-home --uid 10001 dub \
    && install -d -o dub -g dub /data
USER dub
CMD ["python", "-m", "dubbing_video.web"]
