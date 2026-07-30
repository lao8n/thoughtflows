# `bayesian` architecture — blocks, the topic pipeline, and updates

## Why blocks, not just a pipeline

The topic pipeline (`explore.py` → `decisiongraph.py` → `run_ground.py` →
`update.py`) is a fixed sequence *for one topic* — its order is logically
necessary, not a stylistic choice, since you can't classify a new event
against a decision graph that doesn't exist yet, and you can't decide which
variables deserve expensive deep grounding before synthesis has told you
which ones are decisive. But underneath that sequence, every function that
actually calls the model falls into one of seven general shapes, defined by
two mostly-independent axes: **shape** (arity — how many things go in/out,
whether it creates new content vs. revises vs. routes existing content, and
whether its output is *read by a person* or *consumed by control flow*) and
**mode** (does it run on the model's latent knowledge alone, or does it use
a live tool like WebSearch — the property that makes Grounder, below, worth
naming even though it shares its shape with Synthesizer). These are the
reusable primitives — the "Lego blocks" — and they live in
`forecaster/blocks/`, independent of topic-specific prompts and schemas.

## LLM layer & deployment — OpenRouter, headless, no interactive login

`forecaster/llm.py`'s `LLM` class is the only place that talks to a model;
every block and topic-specific module (`explore.py`, `decisiongraph.py`,
`update.py`, `groundtrend.py`, `market.py`, `resolve.py`) calls
`LLM(model).parse(system, user, schema, tools=...)` and never touches a
provider SDK directly — which is what made the underlying provider
swappable without touching a single call site.

Originally built on the Claude Agent SDK (`claude_agent_sdk`), which runs
the `claude` binary under an *interactive* Claude Code CLI login — fine
for local development, but a hard blocker for automatic/scheduled running
(no login session to attach to in a cron job or a container). Migrated to
OpenRouter's OpenAI-compatible chat API (`https://openrouter.ai/api/v1`,
one account, one key, routes to whichever underlying model you point it
at — currently a DeepSeek model), a real API key (`OPENROUTER_API_KEY`)
with no session to keep alive — this is what makes headless deployment
(Cloud Run, Cloud Scheduler, a plain cron container) possible at all; the
model/provider choice matters less than losing the CLI-login dependency.
Routing through OpenRouter rather than DeepSeek's API directly also means
switching the underlying model later (a cheaper/better DeepSeek version,
or a different provider entirely) is a model-string change, not another
migration.

Two things a generic chat-completions call doesn't provide natively that
Claude Code's SDK did, both handled explicitly rather than assumed away:
- **Structured output** — no native JSON-schema output mode. Enforced by
  FORCING a single tool call (`submit_result`) whose parameters are the
  Pydantic schema (`tool_choice` pinned to that function name).
- **Web search** — no hosted search tool. `forecaster/search.py` wires in
  Tavily (`TAVILY_API_KEY`) as a plain `web_search` function tool; when a
  call is grounded (`tools` truthy in `.parse()`), the model can call it
  across several turns before being forced to submit on the last one.
  Swappable — Brave Search API or Serper are drop-in alternatives to
  Tavily if either fits a given deployment's constraints (rate limits,
  region, cost) better.

Cost tracking doesn't use a hand-maintained price table (OpenRouter can
route to any of hundreds of models, so a static table would constantly go
stale) — every call sets `extra_body={"usage": {"include": True}}` and
reads the real USD figure straight off `resp.usage.cost`.

Required env vars going forward: `OPENROUTER_API_KEY` (all calls),
`TAVILY_API_KEY` (only the grounded calls — explore.py's Level-1 phase,
groundtrend.py's Level-2 grounding, resolve.py's resolution checks; every
other call runs `tools=[]` and never touches search). `BAYESIAN_FAST_MODEL`
/ `BAYESIAN_DEEP_MODEL` default to `deepseek/deepseek-chat` for both tiers
— check openrouter.ai/models for the current exact slug (these get
renamed/versioned occasionally) before deploying, and only point the deep
tier at a reasoning model after confirming forced tool calls behave for
that model on OpenRouter.

**A real bug this migration introduced, caught by the first fresh-topic
bootstrap test:** a decision-graph synthesis call produced a
`ForecastSignal` with a resolution deadline of December 2024 — already in
the past relative to the actual date. Root cause: NOTHING in this
codebase ever told the model what today's real date is. Claude Code's SDK
apparently supplied that implicitly the whole time this ran on Claude; a
raw OpenRouter/DeepSeek chat-completions call gets nothing unless the
caller says so, so the model was reasoning about "the future" using
whatever date its training data made likeliest — sometimes already past.
Fixed once, in `LLM._parse()` itself (the one choke point every call in
the entire codebase goes through, regardless of which topic module or
block calls it): every system prompt now gets `"Today's actual date is
{date.today()}."` appended before the request is sent. Verified: the same
topic's re-synthesized signals moved from a `2024-12-31` deadline to
`2026-12-31` after the fix, with no other prompt or schema changes.

**A second, unresolved observation from the same test, not yet a fix:**
the analogies-mining phase returned zero candidates on its very first
round and stopped immediately — `run_to_saturation`'s dry-round check
(`blocks/generators.py`) halts a Generator loop the moment any round
proposes nothing, including round 1, regardless of `min_rounds`. That's
deliberate (never pad with forced low-quality content), but combined with
a cheaper/weaker model than Claude, an unlucky empty first attempt now
ends a mining phase outright where Claude apparently didn't hit this as
often. Worth deciding: tolerate one retry before accepting a dry round 1
specifically, or treat "0 analogies for this topic" as sometimes
genuinely correct and leave it. Not fixed — flagged for a decision.

## Git-backed storage — a private repo instead of a cloud bucket

Cloud Run containers have an EPHEMERAL filesystem — a Cloud Run Job gets a
fresh container per invocation, so anything written to local disk during
one `run_*.py` call is gone by the next one unless it lives somewhere
durable. The obvious default is a cloud storage bucket; instead,
`forecaster/git_storage.py` backs `runs/` with a private git repo
(`lao8n/bayesian-runs`), kept SEPARATE from this application-code repo so
automated per-event data commits never mix into the code's own history or
PRs (`runs/` stays in this repo's `.gitignore`; it's a normal git working
tree of the other repo underneath, which is invisible to this repo
precisely because the path is ignored — no submodule config needed).

The reasoning for git over a bucket: `runs/` is already flat,
diff-friendly JSON/Markdown, and `history.py`'s design is explicitly
append-only for auditability — git gives real versioning and a
genuinely readable "what changed and when" almost for free, which fits
this project's calibration-log philosophy directly, instead of building
that same audit trail on top of an opaque bucket.

Mechanism: every `run_*.py` script calls `sync()` once at the very start
(clone if `runs/` doesn't exist yet; adopt existing local data in place
via `git init` + `remote add` if it predates git-backed storage and would
otherwise be discarded by a naive clone into a non-empty directory; pull
--rebase otherwise) and `push_or_warn(message)` once at the end (commit +
push). `push_or_warn` — not `push` — at call sites deliberately: the
actual data write to local disk already succeeded by the time this runs,
so a storage-layer push failure (network, auth, an org policy) shouldn't
crash an otherwise-successful invocation; it prints a warning and moves
on, and the commit still exists locally to be picked up by the next
`push()` call.

Two real bugs caught while building this, both about correctly
distinguishing "the remote diverged, retry" from "something else is
wrong, don't retry — surface it":
- A first naive version retried EVERY push failure with a `pull --rebase`
  + re-push. On a genuine non-fast-forward rejection that's correct; on
  anything else (a security policy block, bad auth, no network) the retry
  can't fix it and the pull step fails too — with the wrong error
  message ("no tracking information for the current branch"), masking
  the real cause. Fixed by only retrying when stderr actually indicates
  divergence (`rejected` / `non-fast-forward` / `fetch first`); anything
  else raises the real underlying git error as-is.
- `push()` skipped straight past committing AND pushing whenever the
  working tree was already clean — correct for "nothing changed since
  last run," wrong for "a previous run committed successfully but then
  failed to push," which would leave that commit stuck on the local
  machine forever with no further attempt to push it. Fixed by always
  attempting the push step regardless of working-tree state (a no-op,
  "Everything up-to-date", if there's truly nothing new) and only
  skipping the *commit* step when there's nothing to commit.

Correctness depends on at most one process writing at a time — see
"Update mechanism", and the deployment plan's Cloud Run Job concurrency
cap of 1, in `ROADMAP.md` item 10. That cap prevents real content
conflicts (two processes rewriting the same lines of `decisiongraph.json`
concurrently); it does NOT prevent a plain non-fast-forward push
rejection if, say, a local manual run overlaps a scheduled cloud run —
that's the divergence case `push()`'s retry logic exists for.

**Confirmed on this development machine, NOT yet confirmed on Cloud
Run:** an unrelated corporate security policy on this machine blocks
every push to non-approved GitHub destinations (personal repos included)
— real, verified, and not a bug in this code (`sync()`'s clone/pull path
and `push()`'s commit path were both verified working; only the final
network `git push` is blocked here). Cloud Run pushes go over the public
internet from Google's infrastructure and never touch this machine's
policy, so this should work once actually deployed — that's an
expectation to verify on first real deploy, not yet a confirmed fact.

## Topic granularity — micro, mid, macro

Three scales a "topic" could be, and they trade off depth against reuse:

- **Micro** — the topic IS a specific tradeable question (e.g. "Will
  Netanyahu still be PM at end of 2026?"). Running the full pipeline at
  this scope produces maximally deep, focused grounding — nothing dilutes
  it. It doesn't scale: real markets have thousands of live questions, many
  of them adjacent (will X be PM, will there be an early election, will
  the coalition collapse), and each would independently re-mine nearly the
  same theories and analogies. Cost and redundancy both scale linearly,
  badly, with question count.
- **Mid** — the topic is a situation ("Iran-Israel war," ~10 variables).
  This is what's actually built and validated. One synthesis call produces
  many forecast signals from one shared corpus — far cheaper per question
  than micro, and the variables genuinely interact (edges, shared events)
  in a way isolated micro-topics never would. The cost is dilution: any one
  variable's grounding is a fraction of what a dedicated topic would have
  mined for it alone.
- **Macro** — a shared corpus (not necessarily a full decision graph)
  spanning many mid-level topics, so a new mid-topic's `explore` phase
  checks against it before mining from scratch. Maximizes reuse; doesn't
  exist in `bayesian` yet.

**Decision: mid is the default unit of investment. Micro is cheap
derivation on top of a mid-topic, not a separate pipeline** —
`market.py`'s `derive_signal_for_market()` already IS the micro operation:
given a specific question, it doesn't run its own `explore`/
`decisiongraph`, it reads off the relevant mid-topic variable's existing
grounding and derives a fresh, independent probability for that exact
wording. One cheap call, not a full pipeline, and it inherits the
mid-topic's structural depth instead of starting from a blank slate.

**When a standalone topic is actually warranted:** when routing reveals a
genuine gap, not when a question merely exists. The Netanyahu
verdict/pardon/imprisonment markets correctly routed to *nothing* against
the Iran-Israel graph — that graph tracks the war-emergency-driven
suspension of his trial, not his domestic legal process itself. That's the
real trigger for "this needs its own topic" — and even then, it's not a
conceptually distinct "micro pipeline," it's the same `explore`/
`decisiongraph` shape run at a narrower scope (a new mid-topic, sized
appropriately), same as any other topic.

**Macro is deferred, deliberately** — it only pays for itself once there
are several mid-topics running and redundant mining across them becomes
visible (e.g. two unrelated topics both independently mining "1973
surprise-attack dynamics"). That's Roadmap item 6 (cross-topic matcher),
generalized from "check topic A against topic B" to "check every new
mid-topic against one shared corpus." Build it when there's a second or
third mid-topic to test the redundancy hypothesis against, not before.

## The seven block types

| Block | Input shape | Output shape | Consumed by | Backs today |
|---|---|---|---|---|
| **Generator** (`blocks/generators.py`) | the current state of a growing set (as display strings) + an optional "gap" to target | zero-or-more **new** items of a stable type, appended to that set | the loop itself (iterates until dry/capped/judged saturated) | `explore.py`'s notes / analogies / events phases |
| **Judge** (`blocks/generators.py::judge_saturation`) | many existing things of one kind | a boolean + a reason (+ sometimes a gap to target next) | **control flow** — gates whether a Generator keeps iterating, or whether an update escalates to the next tier | the saturation judge inside every Generator loop; the planned rebuild-trigger for `update.py` (see below) is the same category, a different instance |
| **Synthesizer** (`blocks/synthesizers.py`) | many raw items of one type, for ONE topic, formatted into a single prompt | a smaller, differently-shaped set of structured items — new structure, not a revision | a person (or the next stage) reads the structure | `decisiongraph.py`'s `synthesize()` (notes+analogies+events → variables+edges+forecast-signals) |
| **Mapper** (`blocks/mappers.py`) | one existing structured item + new context relevant to it | one revised item of the **same type** | a person reads the revision | `update.py`'s `regenerate_variable()` |
| **Matcher** (`blocks/matchers.py`) | one (or many, batched) new item(s) + a **pool** of existing structured items to search over | zero-or-more pointers into that pool (never new content) | routes to a Mapper, or is read directly as a comparison | `update.py`'s `classify_event()` (pool = one topic's variables) AND `forecaster/market.py`'s `match_markets()` (pool = a live-fetched EXTERNAL pool — real Manifold markets, not another topic's variables) — confirms the "same primitive, wider pool" thesis with a genuinely external pool, not just a hypothetical one |
| **Ranker / Prioritiser** (`blocks/rankers.py`) | many existing structured items, already synthesized | an ordering, a selection, or a committed narrative across them — never new primitive content | **a person** reads it (this is the deliverable itself) | *not yet built* — the planned home for a Liebig-style dominance pass |
| **Grounder** (`blocks/grounders.py`) | one existing structured item (as SCOPE, not something being revised) + live `WebSearch` access | one new, richer structured artifact, with each individual fact tagged by its own source/verification level | a person reads it, AND it feeds back into analysis (Level 1) or sits alongside a variable (Level 2) — see Grounding, below | `forecaster/groundtrend.py`'s `ground_variable()` (Level 2), and `explore.py`'s `_run_grounded_events` (Level 1) |

**Judge vs. Ranker — the distinction that was previously conflated:** both
take "many existing things" and produce a small output. The difference is
who the output is *for*. A Judge's boolean+reason is read by *code* — it
decides whether a loop continues or an update escalates; nobody looks at a
saturation verdict as a deliverable. A Ranker's ordering/commitment is read
by a *person* — "which constraint currently binds the outcome, and how does
that migrate over time" (Liebig's law, ported from
`submission/run_dominance.py`) is the thing you'd put in a report. Same
input shape, opposite consumer, and that's reason enough to keep them
separate categories rather than merging them.

**Why Matcher and Mapper are kept separate** even though both operate on
"one thing": a Mapper always already knows which item it's revising; a
Matcher's entire value is *deciding which item(s), if any* — and the size of
the pool it searches is the composable knob (one topic's variables today,
every topic's variables later, same code).

**Why Synthesizer and Mapper are kept separate** even though both are
one-shot calls with a similar code shape (`llm.parse` + cost extraction):
a Synthesizer builds new structure out of many raw items; a Mapper revises
one item that already has that structure. Conflating them would hide the
difference between "rebuild everything" and "patch one thing."

**Why a Ranker never mints new content, and should self-select whether to
run:** a ranker built for gating-shaped structure (Liebig) shouldn't be
forced onto a topic whose decision graph is mostly `correlates` edges —
that's a signal to skip it, not a bug to route around. (Empirically, this
turned out less common than expected: the Fed-rate topic — a financial,
seemingly reflexive topic — synthesized as gates-heavy, not correlates-heavy.
The hypothesis that gating only shows up in resource/buildout topics looks
too narrow; it may show up whenever a topic has any real causal sequencing,
which is more topics than assumed. Untested against a genuinely non-causal,
pure-sentiment topic.)

**Why Grounder isn't forced to be "a kind of Synthesizer" or "a kind of
Mapper":** it shares Synthesizer's shape (many raw inputs, formatted into a
prompt, → new structure), but the raw material is *live-fetched external
data*, not the topic's own mined corpus — and every fact it returns carries
individual source verification (`web_verified` / `notes_corpus` /
`model_estimate`), a reliability property nothing else in the system has.
Notes and analogies are grounded by citation to something else in the same
corpus; a Grounder's `DataPoint` is grounded by an actual, checked, named
source. That's a different axis (mode: tool-using vs. latent-only) from the
shape axis the other six blocks are organized by, and it's fine for a block
to be defined primarily by mode rather than forced to resolve on shape
alone — the point of this library is flexibility, not taxonomic purity.

## Grounding — two tiers, and why the order matters

Discussed and resolved by checking how `submission/run_gatetracker.py`
actually ran: it read `bench/composed-graph.json`, the *output* of
synthesis+compose, and only ran on the `spine ∪ cross_cutting` subset —
i.e. grounding ran **after** synthesis, targeted at what synthesis had
already flagged as decisive. That ordering isn't arbitrary: synthesis is
cheap (~$0.6-0.7, one call) and decides *what even matters*
(`Variable.leverage`); deep grounding is expensive (multiple WebSearch-
heavy calls) and wasteful to run before you know what's worth it.

But grounding isn't purely a post-hoc enrichment either — real, current,
sourced material should inform the *analysis itself*, not just decorate it
afterward. Resolved as two tiers, both built:

| Tier | What runs | When | Status |
|---|---|---|---|
| **Level 1 — light grounding** | `explore.py`'s Phase 4 (`_run_grounded_events`) — the same `Event` object, `tools=["WebSearch"]` turned on, small round/item caps | **before** `decisiongraph.synthesize()`, so it has some sourced material (`Event.grounding == "web_verified"`) to read alongside purely recalled events | **built** |
| **Level 2 — deep grounding** | `run_ground.py` / `groundtrend.py`'s `ground_variable()` — 5-7 chart-ready metric time-series, mechanism, driving factors, forward call, per `submission/run_gatetracker.py`'s method | **after** synthesis, targeted at `Variable.leverage == "high"` by default (same discipline as submission's spine-gating) | **built** |

Validated end to end on the Iran-Israel run: Level 1 added web-verified
events; Level 2 on variable V1 (Iranian weaponization decision) returned 5
metrics and 18 real, named, dated data points (IAEA reports, ISIS, MEMRI,
CSIS) for $1.37 — and surfaced events genuinely past the model's training
cutoff (a mid-2025 conflict, a Feb-2026 leadership death) that pure latent
recall could never have produced. That's the concrete case for why Level 2
earns its cost on high-leverage variables specifically.

**Grounder should self-select the same way a Ranker does** — not every
variable has a genuine quantifiable proxy (a `%` enrichment figure does,
"regime fragility" doesn't), and forcing the Level-2 schema onto a variable
with no honest metric produces numbers that only look sourced.

## The topic pipeline, block-annotated

```
                    ┌─────────────────────────────────────────┐
                    │  ONE TOPIC (e.g. "Iran-Israel war")       │
                    └──────────────────┬────────────────────────┘
                                       ▼
                    run_explore.py                       [ GENERATOR × 3, each gated by a JUDGE ]
                        Phase 1  notes      (theories/hypotheses/evidence/questions)
                        Phase 2  analogies  (historical archetypes)
                        Phase 3  events     (dated situational facts, recalled)
                        Phase 4  grounded events  (--grounded-events, opt-in)  [ GROUNDER, Level 1 ]
                                       │
                                       ▼  topic.json / topic.md
                    run_decisiongraph.py                 [ SYNTHESIZER ]
                        one deep-model call ->
                          Variables (state_space, reading_rationale, disconfirming_threshold)
                          Edges (interaction structure)
                          ForecastSignals (binary, dated, base_rate_probability
                            -> adjustment_rationale -> probability -> confidence)
                                       │
                                       ▼  decisiongraph.json / .md
                    run_ground.py  (leverage=="high" by default)  [ GROUNDER, Level 2 ]
                        deep, sourced, chart-ready metric time-series per variable
                                       │
                                       ▼  groundtrend.json / .md  (a separate artifact,
                                          does not overwrite the Variable's own reading)
                    run_update.py  --headline "..."        [ see Update mechanism, below ]
                                       │
                                       ▼  decisiongraph.json / .md updated in place

                    (not yet built)                       [ RANKER ]
                    run_dominance.py  — reads decisiongraph.json's variables,
                        ranks them by decisiveness for the OUTCOME (not in
                        isolation), sequences how the binding one migrates
                        over time, self-selects whether the topic's edge
                        vocabulary even supports that framing.
```

## Update mechanism — three tiers, escalating in scope and cost

A single new event doesn't always warrant the same response. Today's
`update.py` only implements Tier 1. Tiers 2 and 3, and the Judge that gates
between them, are designed but **not yet built** — noted explicitly below.

| Tier | What runs | Scope | Approx. cost (measured) | Status |
|---|---|---|---|---|
| **1 — patch** | Matcher (`classify_event`) + Mapper (`regenerate_variable`), once per matched variable | the variable(s) directly relevant to the event, plus their own forecast signals | ~$0.5 (two small calls) | **built** — currently matches only ONE variable per event; needs widening to `matches: list[{variable_id, direction}]` for events that legitimately hit several variables at once |
| **2 — cascade** | Matcher + Mapper again, pool = the directly-hit variable's graph-neighbors (via its Edges) | one hop only, bounded deliberately — unbounded cascade is how one event turns into a full rebuild by stealth, at worse cost than just rebuilding | a few × Tier-1 cost | **not yet built** |
| **3 — rebuild** | Synthesizer (`decisiongraph.synthesize`) re-run on the *entire* topic corpus | the whole graph — can add/remove variables and edges, not just revise readings | ~$0.6–0.7 (one call, but over the full corpus) | **built** (it's just `run_decisiongraph.py` again) — what's missing is the *trigger* to invoke it automatically |

**The escalation trigger is a Judge, not a Ranker** (see the distinction
above) — it doesn't produce a ranking, it produces a stop/go decision
consumed by `update.py`'s own control flow: keep patching, or invoke Tier 3.
Proposed trigger, deliberately starting as plain counting logic before
reaching for a model call (per the "ordinary control flow, model is one
step inside it" rule `explore.py` already follows):
- count events landed since the last full synthesis;
- track a `structural_impact: bool` flag the Matcher sets per event — true
  when the event can't be represented by revising an existing variable's
  *reading* at all, because it needs a variable, state, or actor the graph
  has no slot for yet (patches can only revise existing variables — they
  can't add one);
- rebuild once either crosses a threshold.

**Two independent axes, not one:** how many *topics* a new event is
relevant to (pool width — a Matcher concern; today scoped to one topic, a
cross-topic "cross-pollinator" is the same function with the pool widened
across every topic's variables) is independent of how *deep* it propagates
within one topic's graph (patch → cascade → rebuild — the tier ladder
above). A single event can be narrow-pool/deep (hits one topic hard enough
to force a rebuild) or wide-pool/shallow (touches ten topics' graphs, each
only a one-variable patch).

## Market matching — built, question-first (`forecaster/market.py`, `run_market_match.py`)

**Redesigned once already.** First version matched our own,
independently-invented `ForecastSignal`s against fetched real markets —
signal-first. That's coincidence-dependent: our questions are usually
worded more precisely than what's tradeable, so most runs found nothing,
not because there was no real edge but because nothing forced the two
wordings to line up. Redesigned question-first: start from the real
market's exact wording, derive OUR OWN probability for that exact
question, then compare. Three steps, run strictly after
`decisiongraph.py`:

1. `fetch_manifold_markets(term)` — **plain code, no model call.** Hits
   Manifold's public, unauthenticated `/v0/search-markets`. No credentials,
   no money at risk — most markets are `MANA` (play-money); `token`
   distinguishes `MANA` from `CASH` (`--real-money-only`). Deterministically
   drops `isResolved` and already-past-`closeTime` markets before anything
   downstream sees them.
2. `route_markets_to_variables()` — a Matcher, batched (all fetched markets
   against our variable pool in one call).
3. `derive_signal_for_market()` — for each routed pair, an independent
   probability for the market's *exact* wording, reasoning in the same
   base-rate → adjustment → confidence order as `decisiongraph.py`,
   grounded in that variable's notes/analogies/events. **The market's own
   probability is never passed into this call** — only fetched and
   compared afterward.

**Two real bugs this caught — both fixed with code, not just prompt
tweaks, worth keeping as concrete examples of "own your failure modes"
(see `ROADMAP.md`'s lower-priority section):**

- A stale/resolved market read as a false 64-point "edge" (its deadline had
  already passed, so its near-certain probability reflected a resolved
  question, not a live one — the model even named the mismatch in its own
  rationale and still scored the match "close" anyway). Fixed with a
  deterministic filter in `fetch_manifold_markets`, not a prompt
  instruction — don't trust the model's date reasoning to self-correct
  when a code-level check can make the bad input impossible to see.
- The router initially missed a genuine match ("Will Netanyahu still be PM
  at end of 2026?" ↔ our V9) because it only saw V9's *abstract* framing
  ("domestic political incentive structure"), not the concrete
  `binary_question` wording of V9's own derived signal ("will Netanyahu
  remain in office... by Dec 2026?"). Real markets are worded like
  signals, not like variables. Fixed by showing each variable's own
  tracked questions alongside its abstract description in the routing
  prompt.

Validated end to end: routed and derived an independent 82% for that
Netanyahu question (citing specific events and theories, all pre-comparison)
against the market's 53% — a real 29-point edge — while correctly
self-rating **low confidence** given genuine countervailing uncertainty
(ceasefire collapse, election calendar). Also correctly excluded 8 other
topically-adjacent markets (verdict/pardon/imprisonment questions) with
specific per-market reasoning rather than forcing matches.

`run_market_match.py` writes `market_comparison.json`/`.md` — read-only,
never a trade. Zero or few routed markets per search term is the expected,
honest common case.

## Market comparison — a hard rule, not a preference

`decisiongraph.py` and `update.py` must **never** read a real prediction
market's current price as an input to probability generation. The
comparison against a market's price happens strictly *after* and
*separately* from generating our own probability — at a sizing/execution
step, which should be plain deterministic code (edge × confidence →
act/no-act), not another model call. Violating this doesn't just risk bias
— it means the system would just reconstruct the market's own price with
extra steps, and there'd be no way to distinguish "no edge exists" from
"the model quietly anchored on the market."

Probability generation now has that explicit base-rate → adjustment →
confidence chain (`ForecastSignal.base_rate_probability` /
`adjustment_rationale` / `confidence`, built and validated — see
`ROADMAP.md` item 2). What's still open: the sizing loop has to compare two
independently-updating streams — our own probability (updated via
`update.py`'s tiers) and the market's price (updated on its own cadence) —
not a single snapshot.

## Dashboard — read-only visualization over `history.jsonl`

`forecaster/history.py` is the append-only backbone: every write to a
`decisiongraph.json` (initial synthesis, or an `update.py` revision) logs a
`signal_snapshot` per `ForecastSignal` — `{signal_id, probability,
confidence, trigger, timestamp}` — and every `run_market_match.py` run logs
a `market_comparison` per routed market — `{topic, variable_id,
market_question, our_probability, confidence, market_probability, edge,
timestamp}`. Both are plain JSON lines in `runs/<topic>/history.jsonl`,
appended-to, never rewritten.

`forecaster/dashboard.py` (`run_dashboard.py`) renders two views from that
log, static Markdown + matplotlib PNGs (`Agg` backend, no display, no web
server — same output style as every other artifact in this project):

1. **Probability over time**, scoped to one topic — one line per
   `ForecastSignal`, so a signal's probability visibly moving is directly
   traceable to the `trigger` that caused it (an initial synthesis, or a
   specific `#E<id>` headline via `update.py`). Validated end to end: after
   an IAEA report on Fordow stockpile reconstitution (`#E33`), F7 visibly
   jumped 0.55 → 0.8, logged with `confidence: high` and the triggering
   headline — a real, traceable probability move, not a static snapshot.
2. **Edge vs. conviction scatter**, scoped across *every* topic under
   `runs/` by default (`--this-topic-only` narrows it) — because conviction
   and edge are meant to be compared across everything being tracked, not
   siloed per topic. Point size scales with `|edge|`, color is green/red by
   edge sign, y-axis is confidence (low/medium/high) with light jitter to
   separate overlapping points. This is the "where's a good time to look
   closer" view — big edge *and* high confidence is the prominent
   top-right/bottom-right region; big edge with low confidence is a trap,
   not a signal.

Rows with no market price (`edge is None` — e.g. an illiquid market
Manifold hasn't priced) are excluded from the scatter, not plotted at
`abs(None)` — a real bug caught during the first end-to-end smoke test, now
filtered at read time in `render_edge_confidence_scatter`.

**Deliberately not built**: no execution. The dashboard is read-only by
design, consistent with the hard rule above — it visualizes what our
independent probability and the market's price already are, so a human can
decide whether and when to act; it does not act.

## Resolution tracking and Brier score — the other half of the calibration log

`history.py`'s `signal_snapshot` entries capture what we believed and when;
they say nothing about what actually happened. `forecaster/resolve.py`
(`run_resolve.py`) closes that loop: for each `ForecastSignal`, a
WebSearch-enabled call (reusing the Grounder shape, `ground_once`) checks
whether `resolution_criteria` has actually come true.

Deliberately conservative — `resolved=False` unless the deadline in
`resolution_criteria` has passed **and** there's a clear, checkable public
answer. Forcing an early call would corrupt the log with premature grades;
staying open costs nothing. Validated end to end on the Iran-Israel topic
(all nine signals correctly returned `resolved=False` — every deadline is
Sept 2026 or later, and it's still July 29) and on the Fed-rate topic (F3,
"will Trump's Fed Chair nominee be confirmed by end of Q3 2026", correctly
returned `resolved=True`, citing Kevin Warsh's May 2026 confirmation).

The critical design point: a resolution check does **not** re-forecast.
`history.py`'s `latest_probability(run_dir, signal_id)` pulls the last
`signal_snapshot` probability logged for that signal — the belief held the
moment *before* resolution — and that's the number graded, not a number
computed with the outcome already known. Logged as a third `history.jsonl`
entry kind, `"resolution"`, carrying `{probability, outcome,
brier = (probability - outcome)**2}`.

`compute_brier()` averages `brier` across every resolved signal, across as
many topics as given (`run_resolve.py --brier` with no `run_dir` scans
every topic under `runs/`) — "my Brier score was 0.16 over N resolved
questions" is a real, standing claim once enough signals resolve, not a
one-off. As with the dashboard, a signal with no logged snapshot (topics
that predate `history.py`) resolves fine but is excluded from the Brier
score rather than graded against a fabricated probability — validated by
the Fed-rate topic's F3, which had to be backfilled with a
`signal_snapshot` before its resolution became gradeable.

**A real bug caught while adding the baseline ablation (below):**
`compute_brier()` iterated over every logged `"resolution"` entry, not
deduplicated by signal — a signal legitimately checked more than once
(exactly what happened to F3: first checked before its `signal_snapshot`
backfill, ungradeable, then re-checked after) got counted twice once a
second grading path (`compute_baseline_brier`) existed to expose it.
Fixed with a shared `_latest_resolutions()` helper — one entry per
signal_id, the most recent, used by both Brier functions now.

## Baseline ablation — built (`forecaster/baseline.py`, `run_baseline.py`)

The honest answer to "why not just ask an LLM for a number?" needs a real
comparison, not an assertion that structure helps. For each
`ForecastSignal`, `naive_forecast()` asks the exact same
`binary_question` through ONE bare call — no notes, no analogies, no
grounding, no base-rate/adjustment discipline, just the question and a
minimal schema (`probability`, `rationale`) — and logs it (`kind:
"baseline"`) alongside, never instead of, the pipeline's own logged
probability for that signal.

`history.compute_baseline_brier()` grades the baseline against the exact
same resolution outcomes `compute_brier()` grades the pipeline against
(both now via the same deduplicated `_latest_resolutions()`), so
`run_baseline.py --brier` prints both scores side by side and states
whether the pipeline actually beat the baseline — a real, computed
verdict, not a claim.

**First real result**: the Fed-rate topic's one resolved signal (F3) —
pipeline Brier 0.160, baseline Brier 0.360. The structured pipeline
genuinely won on the one question available so far. Small n, not yet a
standing claim, but the mechanism is proven and strengthens automatically
as more signals resolve — no further code needed, just more data.

## Dashboard, live — built (`dashboard_server.py`)

A small FastAPI service over the exact same `history.jsonl` data layer and
the exact same chart-rendering functions (`forecaster/dashboard.py`'s
`render_probability_chart` / `render_edge_confidence_scatter`) as the
static `run_dashboard.py` — this was a different last-mile over unchanged
data, not a redesign. Routes: `/` (topic index), `/topic/<dir>`
(probability-over-time for one topic), `/edge-conviction` (the scatter
across every topic), `/static/...` (serves the freshly regenerated PNGs).
Each page calls `git_storage.sync()` on load so it reflects the latest
pushed state, and auto-refreshes every 60s via a meta tag — no
client-side JS, no build step, same "read-only, no execution" guarantee
as the static version stated directly in every page footer.

Verified two ways: (1) running locally via `uvicorn dashboard_server:app`
and curling all four route shapes — each returned 200, and the PNG route
returned actual decodable PNG bytes, not just a 200 with an error page;
(2) building and running the real `Dockerfile` image in Docker and
curling the containerized service on its `$PORT`-configured port,
confirming the same image Cloud Run would run actually serves correctly
end to end, not just that it builds.

Meant to run as a standing Cloud Run **Service** (`--min-instances=1`,
always listening), unlike every `run_*.py` script, which runs as a Cloud
Run **Job** (executes once per invocation, then exits) — see
`deploy/deploy.sh`.

## Bootstrapping a new topic in one call (`run_bootstrap.py`)

Chains the stages you'd otherwise run by hand, in the only order that's
logically valid (grounding needs synthesis to have decided leverage
first; market-matching needs variables to route against):
`run_explore.py` → `run_decisiongraph.py` → `run_ground.py` (only
`leverage=="high"` variables) → `run_market_match.py`. Each stage still
writes the exact files its standalone CLI would, and reuses the same
underlying functions rather than shelling out to the other scripts —
`push_or_warn()` fires after EACH stage (and after each grounded variable
within stage 3, not just once at the end), since this is the slowest,
most timeout-prone thing in the pipeline and a partial failure should
still leave everything completed so far committed and pushed.

Resumable the same way the underlying scripts already are: it checks for
`topic.json`/`decisiongraph.json`/already-grounded variable IDs before
redoing any stage, so re-running it on a partially-bootstrapped topic
only fills in what's missing.

**A real caveat surfaced while testing this**: a smoke test intended only
to exercise the resume-detection logic ended up genuinely re-running all
7 grounding calls for real money, because the old `groundtrend.json` on
disk predated an earlier full decision-graph re-synthesis in this
project's history, so its variable IDs didn't match the current graph's
— the resume check correctly saw "0 already done" and (correctly, just
unintentionally) ground everything fresh. `run_bootstrap.py` now prints a
running cost total for the grounding stage so this is visible before it
happens next time; there's no dry-run flag today, so treat any
un-skipped stage as real spend before running it.

## Deployment (`Dockerfile`, `deploy/deploy.sh`)

One image serves both deployment shapes: its default `CMD` runs
`dashboard_server.py` under `uvicorn` (the standing Service), and Cloud
Run Jobs override the container's command to run whichever `run_*.py`
script, per job. `deploy/deploy.sh` is a reference script — Artifact
Registry build/push, Secret Manager secrets for the three credentials
(`OPENROUTER_API_KEY`, `TAVILY_API_KEY`, `RUNS_REPO_TOKEN`), the Cloud
Run Service, Cloud Run Jobs per script, and Cloud Scheduler triggers for
the recurring ones (`run_resolve.py` nightly). **It has not been run
against a real GCP project** — no credentials for one were available
while writing it — so treat it as a reviewed first draft, not a proven
runbook. What IS verified: the `Dockerfile` itself builds cleanly and the
resulting image, run directly in Docker (not Cloud Run), correctly serves
the dashboard on its `$PORT`-configured port — the parts checkable
without a real GCP project.

Deliberately out of scope here (see `ROADMAP.md` item #10.6): anything
that watches real news and calls `run_update.py` automatically. Every
`run_update.py` Job invocation in the deploy script is still a manual
`gcloud run jobs execute ... --args=...` you run when you actually have a
headline.

## What's still topic-specific vs. what's generic

Generic (in `blocks/`): the saturation-loop control flow, the one-shot
call-and-cost-extraction pattern (four near-identical copies across
synthesizers/mappers/matchers/rankers, kept separate per category for
naming clarity rather than DRY'd into one function), `format_pool` — the
thing that makes a Matcher's pool swappable — and `grounders.py`'s
`ground_once`, which is the same one-shot pattern with `tools=["WebSearch"]`
and larger buffer/timeout defaults threaded through.

Topic-specific (in `explore.py` / `decisiongraph.py` / `groundtrend.py` /
`update.py`): every system prompt, every Pydantic schema, and the small
`propose`/`accept` closures that wire a phase's domain logic into the
generic generator loop. Building a genuinely different kind of pipeline (a
cross-topic cross-pollinator, the dominance ranker, or the Tier-2/3 update
escalation) means writing new prompts/schemas and reusing the existing
block plumbing — not touching `blocks/` itself.
