# `bayesian` roadmap

What's built is documented in `ARCHITECTURE.md`. This file is what's next,
in priority order, and why each item matters. "Priority" here is driven by
a specific goal: making the system's *claims* verifiable, not just its
*pipeline* clever — see the rationale on each item.

**Recently shipped:**
- **Baseline ablation** (item 4 below, now BUILT) — `run_baseline.py
  --brier` compares the pipeline's Brier score against a naive
  single-prompt baseline over the same resolved signals; first real
  result (n=1): pipeline 0.160 vs. baseline 0.360. Also fixed a
  double-counting bug in Brier computation surfaced while building this
  — see item 4 for detail.
- **Fixed a real hallucinated-past-date bug, found via a genuine
  fresh-topic bootstrap test** (`Taiwan-China tensions`, small round caps
  to control cost) — the first time `run_bootstrap.py`'s explore/
  decisiongraph/market-match stages actually ran end to end rather than
  hitting already-populated topics. A synthesized `ForecastSignal` had a
  resolution deadline of December 2024 — already past. Root cause:
  nothing in this codebase ever told the model the real current date;
  Claude Code's SDK apparently supplied that implicitly the whole time
  this ran on Claude, and a raw OpenRouter/DeepSeek call gets nothing
  unless told. Fixed once, in `LLM._parse()` (see `ARCHITECTURE.md` →
  "LLM layer & deployment") — every call now gets today's real date
  appended to its system prompt, regardless of which topic module calls
  it. Verified: the same topic's re-synthesized signals moved from
  `2024-12-31` to `2026-12-31` after the fix. A second observation from
  the same test — the analogies phase returned zero candidates on its
  very first round and stopped immediately, per `run_to_saturation`'s
  by-design dry-round check — is flagged in `ARCHITECTURE.md` but NOT
  fixed; worth deciding whether a cheaper/weaker model needs a retry
  tolerance Claude apparently didn't.
- **Bootstrap script, live dashboard, and deploy artifacts** — three
  pieces built together (see `ARCHITECTURE.md` for each): (1)
  `run_bootstrap.py` chains explore → decisiongraph → ground →
  market-match for a brand-new topic in one call, resumable, pushing
  after every stage; caught a real credentials-timing bug in the process
  (every CLI script called `load_dotenv()` INSIDE `main()`, after the
  `forecaster.*` imports at the top of the file had already run and
  frozen `OPENROUTER_API_KEY` as `None` — fixed by moving `load_dotenv()`
  before those imports in all 8 scripts). (2) `dashboard_server.py` — a
  live FastAPI version of the dashboard over the same `history.jsonl` and
  the same chart functions as the static one; verified locally via curl
  AND by building and running the real `Dockerfile` image in Docker and
  curling the containerized service. (3) `Dockerfile` +
  `deploy/deploy.sh` — one image for both the standing dashboard Service
  and the one-shot CLI Jobs; the deploy script itself has NOT been run
  against a real GCP project, only reviewed and syntax-checked.
  **Caveat surfaced while testing (1):** a smoke test meant only to
  exercise resume-detection logic ended up genuinely re-running all 7
  grounding calls for real money, because a stale `groundtrend.json`'s
  variable IDs didn't match the current graph's — cost is now printed
  for that stage so this is visible before it happens again.
- **Migrated off the Claude Agent SDK to OpenRouter** (routed to a
  DeepSeek model; see `ARCHITECTURE.md` → "LLM layer & deployment") — the
  prerequisite for running headless/automatically at all, since the SDK
  needed an interactive CLI login with no session to attach to in a cron
  job or container. `forecaster/llm.py` rewritten against OpenRouter's
  OpenAI-compatible API (forced tool-calling for structured output, real
  USD cost read off `usage.cost` instead of a hand-maintained price
  table); `forecaster/search.py` (new) wires in Tavily as a `web_search`
  function tool, since neither OpenRouter nor the underlying model has a
  hosted search tool. Every call site (`explore.py`/`decisiongraph.py`/
  `update.py`/`groundtrend.py`/`market.py`/`resolve.py`) needed zero
  changes. **Verified live end to end**: a plain structured-output call
  (no tools) returned a valid schema instance with real reported cost
  ($0.00014); a grounded call with the `web_search` tool correctly
  searched, got real current results back, and submitted a valid
  structured answer citing them ($0.0008). Both the forced-tool-call
  output path and the Tavily search loop work as designed.
- **Git-backed storage for `runs/`** (`forecaster/git_storage.py`; see
  `ARCHITECTURE.md` → "Git-backed storage") — a private repo
  (`lao8n/bayesian-runs`) instead of a cloud storage bucket, chosen
  because `runs/` is already flat, diff-friendly JSON/Markdown with an
  append-only history design, so git gives real versioning and a
  human-readable audit trail essentially for free. Solves Cloud Run's
  ephemeral-filesystem problem (every `run_*.py` script now `sync()`s at
  the start and `push_or_warn()`s at the end) without needing a bucket at
  all. Verified: bootstrapping existing local data into the new empty
  repo, the clone/pull path, and the commit path all work correctly; a
  genuine bug was caught and fixed in the process — a naive retry-on-any-
  push-failure would mask real errors (auth/policy) behind a confusing,
  unrelated "no tracking information" error, and a clean-working-tree
  check alone could leave an already-committed-but-unpushed commit stuck
  forever. The actual network push is blocked on this machine by an
  unrelated corporate security policy (confirmed real, not a bug here);
  `push_or_warn()` degrades to a warning rather than crashing when that
  happens, so every script still completes and saves its local write.
- The two-tier grounding design (see `ARCHITECTURE.md` → "Grounding") —
  Level 1 light `WebSearch` verification before synthesis, Level 2 deep
  chart-ready metric time-series after synthesis, targeted at
  `leverage=="high"` variables. Validated on the Iran-Israel run; Level 2
  on one variable pulled 18 real, named, dated data points (IAEA, ISIS,
  MEMRI, CSIS) for $1.37, including events genuinely past the model's
  training cutoff.
- Probability-generation rigor (item 2, below, now marked built) —
  `ForecastSignal` reasons base-rate → adjustment → probability →
  confidence, in that order, instead of outputting a bare float.
- Market-matching, the read-only half of real-market connection (items 3
  and 7, below) — question-first (redesigned from an initial signal-first
  version that mostly found nothing): routes real Manifold markets to our
  variables, derives an independent probability for each market's exact
  wording without ever seeing its price, then compares. No trade placed,
  no credentials needed. Caught and fixed two real bugs with code, not
  prompt tweaks: a stale/resolved market read as a false "edge" (fetch-
  time filter), and abstract variable framing missing a real match that
  the variable's own concrete tracked-question wording would have caught
  (fixed by showing both to the router).
- Dashboard (`forecaster/dashboard.py`, `run_dashboard.py`) — read-only,
  static Markdown + PNG, no execution. Two views over `history.jsonl`: (1)
  probability-over-time, one line per `ForecastSignal`, annotated by what
  triggered each move; (2) an edge-vs-conviction scatter across every
  topic's logged market comparisons, for spotting where a big edge AND
  high confidence coincide. See `ARCHITECTURE.md` → "Dashboard".
- Resolution tracking + Brier score (item 1, below, now marked built) —
  `forecaster/resolve.py`/`run_resolve.py` checks whether a
  `ForecastSignal.resolution_criteria` has come true, grades the last
  logged probability against the outcome, and reports a running Brier
  score. See `ARCHITECTURE.md` → "Resolution tracking and Brier score".

## 1. Calibration log — BUILT

**Status: built and validated.** `history.jsonl` (`forecaster/history.py`)
logs every `ForecastSignal`'s `{probability, confidence, trigger,
timestamp}` on every write — initial synthesis and every `update.py`
revision, so probability drift over time is visible, not just the final
number. `forecaster/resolve.py` (`run_resolve.py`) closes the loop:
conservatively checks (via WebSearch) whether `resolution_criteria` has
actually come true, grades the probability logged right before
resolution (not a re-forecast) against the outcome, and `compute_brier()`
averages `(p - outcome)^2` across every resolved signal, across as many
topics as given.

Validated end to end: Iran-Israel's 9 signals correctly all came back
`resolved=False` (every deadline is Sept 2026 or later, and it's still
July 29 — the check doesn't force a premature call). The Fed-rate topic's
F3 ("will Trump's Fed Chair nominee be confirmed by end of Q3 2026")
correctly resolved `True`, citing Kevin Warsh's actual May 2026
confirmation — grading a backfilled p=0.6 for a Brier of 0.160.

**Why this mattered:** every other item on this list is a claim about
quality. This is the only one that turns a claim into evidence. "My Brier
score was 0.16 over N resolved questions" is now a real, standing claim,
not a hypothetical — it just needs more resolved signals to accumulate.

**What's still open:** comparing our Brier score against the market's own
implied probability at the same timestamps — `market_comparison` and
`resolution` entries both live in `history.jsonl` but nothing joins them
by signal/time yet, so "beat the market on Y% of resolved questions" isn't
computable yet. Also, resolution checks are still run manually
(`run_resolve.py`), not on any schedule as deadlines pass.

This is also the belief-store/calibration-log concept that was in the
original `submission/` architecture sketch (§4, "log-odds, versioned ◄
calibration log on resolution") and never got built — this revives it, now
sitting on decision-graph variables instead of the old crux design.

## 2. Probability-generation rigor — BUILT

**Status: built and validated.** `ForecastSignal` (and `update.py`'s
`UpdatedForecastSignal`) now carry `base_rate_probability: float`,
`adjustment_rationale: str`, and `confidence: Literal["low","medium",
"high"]` alongside `probability` — the prompt forces the model to reason
in order (base rate → case-specific adjustment, cited → final probability
→ confidence) rather than output an unexplained float. Precedent:
`groundtrend.py`'s `GroundTrend` already carried a `confidence` field
(ported from `submission`'s `GateTrend`); this extends the same discipline
to `ForecastSignal`.

Validated on the Fed-rate topic: F1's base rate of 0.35 was adjusted up to
0.4 with four explicitly-named, directionally-tagged factors (#5 shelter
lag and #10 base effects up; #9 supercore stickiness and E5 sticky-PCE
data down). Then validated through `update.py`: a new core-PCE print
correctly left `base_rate_probability` unchanged (a single data point
shouldn't move the reference class) while updating `adjustment_rationale`
and `probability`, with the model explicitly noting the new event was
"corroborating rather than direct confirmation" — exactly the calibrated
epistemic honesty this was built for.

**Why this mattered:** it's upstream of the calibration log (item 1) —
logging a bare, unexplained number is weaker than logging one with a
visible derivation — and it's what makes real sizing possible later
(item 8): you can't weight edge by conviction if conviction was never
captured.

## 3. Real-market connection

**Status: read-only half BUILT (`run_market_match.py`); placing an actual
position not started, deliberately.** Fetching real market prices and
comparing them against our probabilities is done — see item 7. Actually
opening a position (even small-stakes) is a separate step requiring a
specific, deliberate choice of account/platform (Manifold play-money vs.
real-money `CASH` markets vs. Kalshi/Polymarket, which need funded,
KYC'd/wallet-based accounts) — not something to wire up implicitly.

**Why:** a backtest can be curve-fit, consciously or not, after you already
know the answer. A forward position, opened before resolution, can't be.
Three or four real positions with logged outcomes are a stronger interview
story than a hundred backtested ones — and this is what makes the
calibration log (item 1) about something real rather than hypothetical.

## 4. Baseline ablation — BUILT

**Status: built and validated with a real result.** `forecaster/baseline.py`
(`run_baseline.py`) asks each `ForecastSignal`'s exact question through a
single naive prompt — no notes, no analogies, no grounding, no base-rate/
adjustment discipline — and logs it (`kind: "baseline"` in `history.jsonl`)
alongside, never instead of, the pipeline's own logged probability.
`history.compute_baseline_brier()` grades it against the exact same
resolution outcomes `compute_brier()` grades the pipeline against, so
`run_baseline.py --brier` prints both scores head to head.

**First real result**: on the Fed-rate topic's one resolved signal (F3,
Trump's Fed Chair nominee confirmation), the pipeline scored Brier 0.160
against the naive baseline's 0.360 — the pipeline genuinely beat the
single-prompt baseline on the one question available so far. Small n (1),
so not yet a standing claim, but the mechanism is proven and will
accumulate more data points as more signals resolve.

**A real bug caught while building this**: `compute_brier()` and the new
`compute_baseline_brier()` both iterated over every logged `resolution`
entry, not deduplicated by signal — a signal checked more than once (this
project's Fed-rate F3 was legitimately re-checked after being backfilled
with a snapshot) was silently counted twice. Fixed with a shared
`_latest_resolutions()` helper that keeps only the most recent resolution
per signal; both Brier functions now use it.

**Why this mattered:** the honest question "why not just ask an LLM for a
number?" now has a real, computed answer instead of an assertion that
structure helps — "the structured pipeline's Brier score was X vs. Y for
a single-prompt baseline over the same N resolved questions" is a claim
that gets stronger every time a new signal resolves.

## 5. Update mechanism — Tiers 2 and 3

**Status: Tier 1 built, Tiers 2-3 designed but not built** (full design in
`ARCHITECTURE.md` → "Update mechanism").

- **Multi-match `EventClassification`** — widen from one `variable_id` to
  `matches: list[{variable_id, direction}]`. Small schema change; needed
  before cascade or cross-topic matching are useful, since both assume an
  event can legitimately hit more than one thing at once.
- **Tier 2 — bounded one-hop cascade** — after a Tier-1 patch, re-run
  Matcher+Mapper with the pool restricted to the hit variable's graph
  neighbors (via its Edges). Deliberately bounded to one hop — unbounded
  cascade is how one event turns into a full rebuild by stealth, at worse
  cost than just rebuilding.
- **Tier 3 rebuild-trigger Judge** — a stop/go decision (not a Ranker —
  see `ARCHITECTURE.md`'s Judge/Ranker distinction) that decides when
  accumulated patches mean the graph's *structure* (not just readings) is
  stale. Start as plain counting logic: events-since-last-rebuild count,
  plus a `structural_impact: bool` flag the Matcher sets when an event
  can't be represented by revising an existing variable at all (it needs a
  variable/state/actor the graph has no slot for).

**Why this matters beyond correctness:** it's the concrete answer to "won't
this get expensive with lots of events streaming in?" — Tier 1 stays cheap
(~$0.5/event) and handles the bulk of volume; Tier 3 (~$0.6-0.7, reads the
whole corpus) only fires when the counting/flag logic says the structure
actually needs it, not on every event.

## 6. Cross-topic matcher (the "cross-pollinator")

**Status: not started, but no new code shape needed** — `format_pool`
already supports a multi-topic pool (it prefixes entries with a `topic` key
when present). What's missing is the call site: a version of
`classify_event` that reads variables from *every* topic's `decisiongraph.json`,
not just one, so an event like a major model release can be routed to
several topics' graphs in one pass instead of requiring a human to
manually re-run `update.py` once per affected topic.

**Why:** this is the mechanism that makes "notes/analogies reused across
models" (the original motivating idea for this whole project) actually
real, rather than aspirational.

## 7. Market-matching — BUILT, question-first (`forecaster/market.py`, `run_market_match.py`)

**Status: built and validated, using Manifold** (its public
`/search-markets?term=` needs no auth, unlike Polymarket/Kalshi's
tag/category-browse-only APIs). Redesigned once already — see
`ARCHITECTURE.md` → "Market matching" for the full before/after: the
original signal-first version (match our own invented questions against
real markets) was coincidence-dependent and mostly found nothing. Rebuilt
question-first — route a real market's exact wording to the relevant
variable (a Matcher), then derive an independent probability for THAT
exact question (never seeing the market's price), then compare.

Two real bugs caught and fixed with code, not prompt tweaks: a stale/past-
deadline market read as a false 64-point edge (fixed with a deterministic
filter in the fetch step), and the router initially missing a genuine
match because it only saw a variable's abstract framing, not its concrete
tracked-question wording (fixed by showing both). Validated end to end: a
real 29-point edge (our 82% vs. their 53% on a Netanyahu tenure question),
correctly self-rated **low confidence** given genuine countervailing
uncertainty — edge and conviction both visible, not just a number.

Output is read-only: a comparison table (our probability + confidence vs.
their live price + edge), never a trade. Zero or few routed markets per
search term remains the expected, honest common case.

## 8. Sizing / execution loop

**Status: design only, deliberately not building yet** — flagged as
needing more thought before code. Two hard rules already set (see
`ARCHITECTURE.md` → "Market comparison"): our probability must never read
the market's price as an input, and the comparison/sizing step must be
plain deterministic code (edge × confidence → act/no-act), not another
model call — this is arithmetic, not judgment.

**What's still unresolved:** our probability updates on its own cadence
(via `update.py`'s tiers), the market's price updates on its own cadence
(order flow) — the sizing decision is a comparison of two independently-
moving series, not a single snapshot. Open questions: how often to
re-check (every one of our updates? every market tick? a throttle?), and
whether confidence should decay if our probability hasn't been refreshed
in a while even when nothing new has happened. Depends on item 2
(probability rigor) existing first — there's no confidence to weight edge
by until that's built.

## 9. Dominance Ranker (Liebig's law of the minimum)

**Status: deferred, now has an empirical data point.** Originally deferred
until there was a second, differently-shaped topic to test whether a
gating-style ranker should even run on it. The Fed-rate topic run gave that
data point — its edges came back gates-heavy (`{gates: 4, substitutes_for:
3, correlates: 2, chokepoint_controlled_by: 1}`), not correlates-heavy as
hypothesized for a "reflexive" financial topic. Worth revisiting: either
the self-selection heuristic (edge-kind ratio) needs a genuinely
non-causal topic to test against, or gating-style rankers generalize more
widely than assumed and this can move up the priority list.

## 10. Google Cloud deployment (new, high priority)

**Status: LLM layer, persistent storage, containerization, and the
Service/Job run-shape split are all built and verified as far as
possible without a real GCP project (see "Recently shipped"). What's
left is genuinely cloud-side — creating the secrets and actually running
the deploy script against a real project — plus item 6 (event ingestion),
which is separate scope entirely.** In order:

1. ~~Verify the OpenRouter migration against real keys.~~ **Done** — a
   plain call and a grounded (Tavily) call both round-tripped for real.
   Still worth running the fuller pipeline smoke tests (`run_explore.py`
   on a small topic through to `run_decisiongraph.py`) before fully
   trusting cost/quality at scale, and double-checking
   `openrouter.ai/models` for the exact current DeepSeek slug.
2. ~~Persistent storage.~~ **Built and mostly verified** — instead of a
   GCS bucket, `runs/` is now backed by a private git repo
   (`lao8n/bayesian-runs`; see `ARCHITECTURE.md` → "Git-backed storage").
   Every `run_*.py` script calls `sync()` at the start (clone/pull) and
   `push_or_warn()` at the end (commit + push, warns rather than crashes
   on failure) — this solves the Cloud Run ephemeral-filesystem problem
   AND gives free versioning/audit trail, fitting this project's
   calibration-log philosophy better than an opaque bucket would.
   Verified locally: bootstrap (adopting this project's existing local
   `runs/` data into the new empty repo), `sync()`'s clone/pull path, and
   `push()`'s commit path all work correctly. **NOT yet verified: an
   actual successful push.** This machine has a corporate egress security
   policy that blocks ALL pushes to non-approved GitHub destinations
   (personal repos included) — confirmed real and unrelated to any bug
   here. Cloud Run pushes go over the public internet from Google's
   infrastructure, never touching that policy, so this should work once
   actually deployed — but that's an expectation, not a confirmed fact,
   until the first real Cloud Run push succeeds.
3. ~~Containerize.~~ **Built and verified.** A single `Dockerfile` — no
   code needed anything beyond what's importable via pip. Verified two
   ways: the image builds cleanly, and running it directly in Docker
   (not Cloud Run) and curling it confirms `dashboard_server.py` actually
   serves correctly on its `$PORT`-configured port — the part checkable
   without a real GCP project.
4. **Secrets.** `deploy/deploy.sh` documents creating `OPENROUTER_API_KEY`
   / `TAVILY_API_KEY` / `RUNS_REPO_TOKEN` in Secret Manager (not baked
   into the image or committed to `.env`) — not yet actually created,
   since that requires a real GCP project.
5. ~~Decide the run shape.~~ **Decided and built both.** `deploy/deploy.sh`
   deploys `dashboard_server.py` (new — see "Recently shipped") as a
   standing Cloud Run *Service*, and every `run_*.py` CLI script as a
   Cloud Run *Job* (one-shot, overriding the image's default command per
   job), with Cloud Scheduler triggering the recurring ones. **This
   script has not been run against a real GCP project** — authored for
   review, not executed; treat it as a first draft.
6. **What still needs a human/automation to feed events in.** `run_update.py`
   takes a headline as a CLI arg — there's no news-monitoring layer that
   watches for real headlines and calls it automatically. Out of scope for
   getting the LLM layer deployed, but worth flagging now: "runs on Cloud"
   and "updates itself on real events with no human in the loop" are two
   different milestones.

## Lower priority / later

- **Topic registry** — an index across `runs/*/` (topic, last-updated,
  variable count) once there are enough topics running that "which ones
  exist and are they stale" stops being trivially answerable by `ls`.
- **Failure-mode write-ups** — as real events get processed, keep a running
  note of cases where the Matcher misrouted, or a `disconfirming_threshold`
  didn't update fast enough. Owning specific failure modes is a stronger
  credibility signal than claiming the system doesn't have any.
