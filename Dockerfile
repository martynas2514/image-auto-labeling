FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

WORKDIR /workspace

COPY pyproject.toml uv.lock ./
RUN uv sync

COPY src ./src
COPY examples ./examples

ENV MPLBACKEND=Agg

CMD ["uv", "run", "python", "-m", "src.run_pipeline", "--help"]

