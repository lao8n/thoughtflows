"""Git-backed persistence for `runs/` — a private data repo used instead
of a cloud storage bucket. `runs/` is already flat, diff-friendly JSON/
Markdown with an append-only history design (`history.py`) — git gives
real versioning and a human-readable audit trail for free, which fits
this project's "auditable calibration log" philosophy directly, instead
of stashing the same data in an opaque bucket.

Kept as a SEPARATE repo from the application code — `runs/` stays in
THIS repo's `.gitignore`, so automated per-event data commits never mix
into the code's own commit history/PRs. `runs/` is itself a normal git
working tree of that separate repo; nothing special (no submodule config)
is needed for the app repo to ignore it, since the path is gitignored.

Not automatic on every read/write — each `run_*.py` script calls `sync()`
once at the start (pull latest) and `push(message)` once at the end
(commit + push), matching the existing one-shot-per-invocation shape.
Correct under the assumption that at most one process writes at a time
(Cloud Run Job concurrency capped at 1 in deployment) — see
`ARCHITECTURE.md` -> "Git-backed storage" for what that cap does and
doesn't cover (a local manual run overlapping a scheduled cloud run isn't
covered by the cap, which is why `push()` retries once on rejection).

No-ops entirely (silently) if `RUNS_REPO_URL` isn't set — falls back to
plain local files, exactly like before this module existed. That's the
right default for local development without a configured data repo.
"""
from __future__ import annotations

import os
import subprocess

RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
RUNS_REPO_URL = os.getenv("RUNS_REPO_URL", "")
# Only needed where there's no ambient git credential helper (e.g. Cloud
# Run) — a GitHub PAT with repo scope, embedded into the HTTPS URL. Local
# dev usually doesn't need this if `gh auth login` already configured
# git's own credential helper.
RUNS_REPO_TOKEN = os.getenv("RUNS_REPO_TOKEN", "")
GIT_NAME = os.getenv("RUNS_GIT_NAME", "bayesian-pipeline")
GIT_EMAIL = os.getenv("RUNS_GIT_EMAIL", "bayesian-pipeline@users.noreply.github.com")


def _authed_url() -> str:
    if not RUNS_REPO_TOKEN or not RUNS_REPO_URL.startswith("https://"):
        return RUNS_REPO_URL
    return RUNS_REPO_URL.replace("https://", f"https://x-access-token:{RUNS_REPO_TOKEN}@", 1)


def _run(*args: str, check: bool = True) -> str:
    result = subprocess.run(["git", *args], cwd=RUNS_DIR, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def sync() -> None:
    """Ensure `runs/` exists and is up to date with the remote. Clones
    fresh into an empty/missing `runs/` (first run on a new machine or
    container); if `runs/` already has local data but no `.git` (this
    project's data predates git-backed storage), adopts it in place via
    `git init` + `remote add` instead of cloning over it, which would fail
    on a non-empty directory and would otherwise discard that data.
    Otherwise pulls with rebase so linear history survives concurrent
    writers without a merge commit. A brand-new remote with no commits yet
    clones/pulls fine but leaves nothing to reconcile — expected on this
    project's very first run, not an error."""
    if not RUNS_REPO_URL:
        return
    has_git = os.path.exists(os.path.join(RUNS_DIR, ".git"))
    if not has_git:
        preexisting = os.path.isdir(RUNS_DIR) and os.listdir(RUNS_DIR)
        if preexisting:
            _run("init")
            _run("remote", "add", "origin", _authed_url())
        else:
            os.makedirs(os.path.dirname(RUNS_DIR), exist_ok=True)
            subprocess.run(["git", "clone", _authed_url(), RUNS_DIR], check=True, capture_output=True, text=True)
            return  # freshly cloned — nothing local to reconcile
    _run("config", "user.name", GIT_NAME)
    _run("config", "user.email", GIT_EMAIL)
    result = subprocess.run(["git", "pull", "--rebase", "--allow-unrelated-histories"],
                            cwd=RUNS_DIR, capture_output=True, text=True)
    stderr_lower = result.stderr.lower()
    if result.returncode != 0 and not any(s in stderr_lower for s in
            ("unborn", "couldn't find remote ref", "refusing to merge unrelated histories", "no such ref",
             "no tracking information")):
        raise RuntimeError(f"git pull --rebase failed: {result.stderr.strip()}")


def push(message: str) -> None:
    """Commit everything currently in `runs/` and push. Retries once with
    a pull --rebase ONLY if the push was rejected because the remote moved
    since `sync()` (the case a Cloud Run concurrency cap of 1 doesn't
    cover) — any other failure (auth, network, an org policy block) is
    raised as-is, since retrying after a pull can't fix those and would
    otherwise mask the real error behind a confusing, unrelated one (a
    pull with no push having ever succeeded has no tracking info to pull
    against). Skips the COMMIT if there's nothing new (e.g. an update
    event that turned out not to be relevant to anything) but always
    still attempts the PUSH — a no-op if there's nothing to push, but
    critical if a previous run committed and then failed to push (a
    clean working tree would otherwise leave that commit stuck forever)."""
    if not RUNS_REPO_URL:
        return
    _run("add", "-A")
    if _run("status", "--porcelain"):
        _run("commit", "-m", message)
    branch = _run("branch", "--show-current") or "main"
    result = subprocess.run(["git", "push", "-u", "origin", branch], cwd=RUNS_DIR, capture_output=True, text=True)
    if result.returncode == 0:
        return
    stderr_lower = result.stderr.lower()
    if any(s in stderr_lower for s in ("rejected", "non-fast-forward", "fetch first")):
        _run("pull", "--rebase")
        _run("push", "-u", "origin", branch)
        return
    raise RuntimeError(f"git push failed (not a divergence — check auth/network/org policy): {result.stderr.strip()}")


def push_or_warn(message: str) -> None:
    """Same as `push()`, but a failure prints a warning and returns instead
    of raising — for CLI call sites where the actual data write already
    succeeded locally, and a storage-layer push failure (network, a
    corporate egress policy, auth) shouldn't take down an otherwise-
    successful run. The commit still exists locally either way and will
    be retried on the next `push()` call (see its docstring)."""
    try:
        push(message)
    except RuntimeError as e:
        print(f"  warning: git push failed, local write is still saved — {e}")
