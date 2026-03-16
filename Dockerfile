FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

WORKDIR /workspace

COPY pyproject.toml uv.lock ./
RUN uv sync

COPY src ./src
COPY run_mnist_bootstrapping.py ./

ENV MPLBACKEND=Agg

CMD ["uv", "run", "python", "run_mnist_bootstrapping.py"]


