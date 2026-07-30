"""Live dashboard — a small FastAPI service rendering the same charts and
tables as `run_dashboard.py`, on request instead of once to static files.
Same read-only guarantee: this only visualizes what's already in
`history.jsonl` (probability snapshots, market comparisons) so a human
can decide what to act on — no execution, no trade placed, ever.

    uvicorn dashboard_server:app --host 0.0.0.0 --port 8080

Meant to run as a standing Cloud Run SERVICE (not a Job, unlike every
run_*.py script — those run once and exit; this keeps listening). See
ARCHITECTURE.md -> "Dashboard, live" for why this didn't exist earlier
and what it reuses from forecaster/dashboard.py.
"""
from __future__ import annotations

import glob
import html
import json
import os

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse

from forecaster.dashboard import render_edge_confidence_scatter, render_probability_chart
from forecaster.git_storage import sync

RUNS_ROOT = "runs"
REFRESH_SECONDS = 60

app = FastAPI(title="bayesian — live dashboard")

PAGE = """<html><head><title>{title}</title>
<meta http-equiv="refresh" content="{refresh}">
<style>body{{font-family:sans-serif;max-width:900px;margin:2em auto}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px 8px;font-size:0.9em}}
img{{max-width:100%}}</style></head>
<body><a href="/">&larr; all topics</a>{body}
<p><i>Read-only — no execution, no trade placed. Auto-refreshes every {refresh}s.</i></p>
</body></html>"""


def _topics() -> list[str]:
    return sorted(
        os.path.basename(d) for d in glob.glob(os.path.join(RUNS_ROOT, "*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "topic.json"))
    )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    sync()
    items = "".join(f'<li><a href="/topic/{html.escape(t)}">{html.escape(t)}</a></li>' for t in _topics())
    body = f"<h1>Topics</h1><ul>{items}</ul><p><a href=\"/edge-conviction\">edge vs. conviction (all topics)</a></p>"
    return PAGE.format(title="bayesian — dashboard", refresh=REFRESH_SECONDS, body=body)


@app.get("/topic/{topic_dir}", response_class=HTMLResponse)
def topic_page(topic_dir: str):
    sync()
    run_dir = os.path.join(RUNS_ROOT, topic_dir)
    topic_path = os.path.join(run_dir, "topic.json")
    if not os.path.exists(topic_path):
        return HTMLResponse(f"<p>no such topic: {html.escape(topic_dir)}</p>", status_code=404)
    topic = json.load(open(topic_path, encoding="utf-8")).get("topic", topic_dir)

    prob_png = os.path.join(run_dir, "prob_over_time.png")
    prob_chart, prob_rows = render_probability_chart(run_dir, topic, prob_png)

    rows_html = "".join(
        f"<tr><td>{r['timestamp'][:19]}</td><td>{html.escape(r['signal_id'])}</td>"
        f"<td>{r['probability']:g}</td><td>{html.escape(str(r.get('confidence', 'n/a')))}</td>"
        f"<td>{html.escape(r['trigger'])}</td></tr>"
        for r in sorted(prob_rows, key=lambda r: r["timestamp"])
    )
    if prob_chart:
        img = f'<img src="/static/{html.escape(topic_dir)}/prob_over_time.png?v={int(os.path.getmtime(prob_png))}">'
        table = (f"<table><tr><th>when</th><th>signal</th><th>probability</th><th>confidence</th>"
                 f"<th>trigger</th></tr>{rows_html}</table>")
    else:
        img, table = "<p>no probability history yet</p>", ""

    body = f"<h1>{html.escape(topic)}</h1><h2>Probability over time</h2>{img}{table}"
    return PAGE.format(title=topic, refresh=REFRESH_SECONDS, body=body)


@app.get("/edge-conviction", response_class=HTMLResponse)
def edge_conviction() -> str:
    sync()
    scan_dirs = sorted(d for d in glob.glob(os.path.join(RUNS_ROOT, "*")) if os.path.isdir(d))
    out_png = os.path.join(RUNS_ROOT, "_edge_conviction.png")
    chart, rows = render_edge_confidence_scatter(scan_dirs, out_png)

    rows_html = "".join(
        f"<tr><td>{html.escape(r['topic_dir'])}</td><td>{html.escape(r['variable_id'])}</td>"
        f"<td>{html.escape(r['market_question'][:60])}</td><td>{r['our_probability']:g} ({html.escape(r['confidence'])})</td>"
        f"<td>{r['market_probability']:g}</td><td>{r['edge']:+.2f}</td></tr>"
        for r in sorted(rows, key=lambda r: -abs(r["edge"]))
    )
    if chart:
        img = f'<img src="/static/_edge_conviction.png?v={int(os.path.getmtime(out_png))}">'
        table = (f"<table><tr><th>topic</th><th>variable</th><th>market</th><th>our P (conf)</th>"
                 f"<th>market P</th><th>edge</th></tr>{rows_html}</table>")
    else:
        img, table = "<p>no market comparisons logged yet</p>", ""

    body = f"<h1>Edge vs. conviction — all topics</h1>{img}{table}"
    return PAGE.format(title="edge vs conviction", refresh=REFRESH_SECONDS, body=body)


@app.get("/static/{topic_dir}/{filename}")
def static_topic_file(topic_dir: str, filename: str):
    path = os.path.join(RUNS_ROOT, topic_dir, filename)
    if not os.path.exists(path):
        return HTMLResponse("not found", status_code=404)
    return FileResponse(path)


@app.get("/static/{filename}")
def static_root_file(filename: str):
    path = os.path.join(RUNS_ROOT, filename)
    if not os.path.exists(path):
        return HTMLResponse("not found", status_code=404)
    return FileResponse(path)
