# One image, two deployment shapes on Cloud Run:
#   - a standing SERVICE running dashboard_server.py (this image's default CMD)
#   - one-shot JOBS running any run_*.py CLI script, overriding the command
#     per job (e.g. `python run_resolve.py runs/iran_israel_war`)
# See deploy/deploy.sh for both.
FROM python:3.12-slim

WORKDIR /app

# git: required by forecaster/git_storage.py to clone/pull/push the
# separate private runs/ data repo (see ARCHITECTURE.md -> "Git-backed storage").
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "uvicorn dashboard_server:app --host 0.0.0.0 --port ${PORT}"]
