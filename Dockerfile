FROM rayproject/ray:2.61.0-py312-cpu

WORKDIR /app
COPY --chown=ray:users pyproject.toml README.md ./
COPY --chown=ray:users src ./src
RUN pip install --no-cache-dir .
