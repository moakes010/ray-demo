FROM rayproject/ray:2.61.0-py312-cpu

WORKDIR /app
COPY --chown=ray:users requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=ray:users *.py ./
