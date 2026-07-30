#!/usr/bin/env bash
# Reference deploy script for the `bayesian` pipeline on Google Cloud.
#
# THIS SCRIPT HAS NOT BEEN RUN AGAINST ANY REAL GCP PROJECT. It was
# authored for review, not executed — no gcloud credentials for a real
# project were available while writing this. Read it, adjust the
# variables below, then run each section yourself (or the whole thing)
# once you're happy with it. Everything here is additive/idempotent
# where gcloud allows (`--quiet` create-or-update patterns), but treat
# it as a first draft, not a proven runbook.
#
# What this sets up:
#   1. Artifact Registry repo + build/push the one Docker image
#   2. Secret Manager secrets for the three credentials this needs
#   3. A Cloud Run SERVICE for dashboard_server.py (standing, always on)
#   4. Cloud Run JOBS for the one-shot CLI scripts (run once per invocation,
#      concurrency capped at 1 — see ARCHITECTURE.md -> "Git-backed storage"
#      for why that cap matters: it's what makes the git-based runs/ storage
#      correctness argument hold)
#   5. Cloud Scheduler jobs to trigger run_resolve.py and run_dashboard.py
#      (a static refresh, redundant with but complementary to the live
#      service) on a recurring cadence
#
# What this does NOT set up (deliberately out of scope — see ROADMAP.md
# item #10.6): anything that watches real news and calls run_update.py
# automatically. Every run_update.py invocation below is a manual
# `gcloud run jobs execute ... --args=...` you run when you have a
# headline, until that piece exists.

set -euo pipefail

# --- Fill these in ---------------------------------------------------
PROJECT_ID="your-gcp-project-id"
REGION="us-central1"
REPO_NAME="bayesian"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/pipeline:latest"
RUNS_REPO_URL="https://github.com/lao8n/bayesian-runs.git"
# -----------------------------------------------------------------------

gcloud config set project "$PROJECT_ID"

# 1. Artifact Registry + build/push -------------------------------------
gcloud artifacts repositories create "$REPO_NAME" \
    --repository-format=docker --location="$REGION" \
    --description="bayesian forecasting pipeline" || true  # ok if it already exists

gcloud builds submit --tag "$IMAGE" ..   # build context is the bayesian/ dir (parent of deploy/)

# 2. Secrets --------------------------------------------------------------
# Run these once, interactively, so the values never land in shell history
# or this file:
#   printf '%s' "$OPENROUTER_API_KEY" | gcloud secrets create openrouter-api-key --data-file=-
#   printf '%s' "$TAVILY_API_KEY"     | gcloud secrets create tavily-api-key     --data-file=-
#   printf '%s' "$RUNS_REPO_TOKEN"    | gcloud secrets create runs-repo-token    --data-file=-
# (RUNS_REPO_TOKEN is a GitHub PAT with repo scope for lao8n/bayesian-runs —
# Cloud Run has no ambient `gh`-configured credential helper the way this
# dev machine does, so git_storage.py needs this to authenticate pushes.)
echo "Create the three secrets above manually/interactively before continuing, then re-run from here."

SECRETS_FLAGS="OPENROUTER_API_KEY=openrouter-api-key:latest,TAVILY_API_KEY=tavily-api-key:latest,RUNS_REPO_TOKEN=runs-repo-token:latest"

# 3. Cloud Run Service — the live dashboard -----------------------------
gcloud run deploy bayesian-dashboard \
    --image="$IMAGE" \
    --region="$REGION" \
    --set-env-vars="RUNS_REPO_URL=${RUNS_REPO_URL}" \
    --set-secrets="$SECRETS_FLAGS" \
    --min-instances=1 --max-instances=1 \
    --allow-unauthenticated=false   # flip to --allow-unauthenticated if you want it public; default requires IAM auth

# 4. Cloud Run Jobs — one per CLI script that runs on a schedule or on demand.
# --max-retries=0 deliberately: a git push conflict/failure already degrades
# to a warning inside the script (push_or_warn), and retrying a whole job on
# any other failure could double-run an expensive LLM call.
create_job () {
  local job_name="$1"; shift
  gcloud run jobs create "$job_name" \
      --image="$IMAGE" \
      --region="$REGION" \
      --set-env-vars="RUNS_REPO_URL=${RUNS_REPO_URL}" \
      --set-secrets="$SECRETS_FLAGS" \
      --max-retries=0 \
      --task-timeout=1800 \
      --command=python \
      --args="$@" || \
  gcloud run jobs update "$job_name" \
      --image="$IMAGE" --region="$REGION" \
      --set-env-vars="RUNS_REPO_URL=${RUNS_REPO_URL}" \
      --set-secrets="$SECRETS_FLAGS" \
      --command=python --args="$@"
}

# Scheduled jobs (no topic-specific args — these scan every runs/* topic):
create_job bayesian-resolve-all  "run_resolve.py"
create_job bayesian-dashboard-refresh "run_dashboard.py,runs/PLACEHOLDER_TOPIC"  # one job per topic you want statically refreshed, or drop this in favor of the live service above

# On-demand jobs (run manually with `gcloud run jobs execute ... --args=...`
# when you actually have a headline or a new topic — see ROADMAP.md #10.6):
create_job bayesian-update      "run_update.py"
create_job bayesian-bootstrap   "run_bootstrap.py"
create_job bayesian-market-match "run_market_match.py"

# 5. Cloud Scheduler — recurring triggers for the scheduled jobs above ---
gcloud scheduler jobs create http bayesian-resolve-nightly \
    --location="$REGION" \
    --schedule="0 6 * * *" \
    --uri="https://${REGION}-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/${PROJECT_ID}/jobs/bayesian-resolve-all:run" \
    --http-method=POST \
    --oauth-service-account-email="$(gcloud iam service-accounts list --filter='displayName:Compute Engine default service account' --format='value(email)')"

echo "Reference deploy complete — REVIEW EVERYTHING ABOVE BEFORE RUNNING. Nothing here has been executed."
