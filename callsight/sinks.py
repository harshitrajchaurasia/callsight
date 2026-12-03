"""Write-outs: a Monday item per call (action items as subitems, summary + alerts as an update) and a GHL contact note.

Both are off unless their env vars are set, and both only create records: no notifications, @mentions or people
columns, so nobody watching the board is pinged by this code. Failures are logged and never lose the call (it's
already saved).
"""
import json
import logging
import os
import re
import time
from datetime import date
from html import escape

import requests

from .config import CLIENTS, RULES
from .models import CallResult

log = logging.getLogger(__name__)
MONDAY = "https://api.monday.com/v2"
GHL = "https://services.leadconnectorhq.com"
MUTATIONS = {
    "item": "mutation ($board: ID!, $name: String!, $cols: JSON) { create_item (board_id: $board, item_name: $name, "
            "column_values: $cols, create_labels_if_missing: true) { id } }",
    "columns": "mutation ($board: ID!, $item: ID!, $cols: JSON!) { change_multiple_column_values (board_id: $board, "
               "item_id: $item, column_values: $cols, create_labels_if_missing: true) { id } }",
    "subitem": "mutation ($parent: ID!, $name: String!) { create_subitem (parent_item_id: $parent, item_name: $name) { id } }",
    "update": "mutation ($item: ID!, $body: String!) { create_update (item_id: $item, body: $body) { id } }",
}


def report_parts(r: CallResult) -> dict:
    """The Monday update / GHL note for a call, in parts, so the approve preview shows exactly what report() sends."""
    timed = any(s.end > s.start for s in r.segments)  # audio has times; a pasted transcript only has line numbers

    def where(at: float | None) -> str:
        return "" if at is None else f"{int(at) // 60:02d}:{int(at) % 60:02d}" if timed else f"line {int(at) + 1}"
    i = r.insight
    return {"summary": i.summary, "scores": f"Sentiment {i.sentiment}, risk of leaving {i.churn_risk:.0%}",
            "alerts": [plain(a) for a in r.alerts],
            "points": [{"kind": KIND.get(c.kind, c.kind.replace("_", " ")), "text": c.text, "where": where(c.at), "found": c.found}
                       for c in r.checks]}


def report(r: CallResult) -> list[str]:
    """The summary, alerts and checked points as plain lines, shared by Monday and GHL."""
    p = report_parts(r)
    return [p["summary"], p["scores"], *p["alerts"],
            *(f"{'' if x['found'] else '[unverified] '}{x['kind']}: {x['text']}" + (f" ({x['where']})" if x["where"] else "")
              for x in p["points"])]


def plain(alert: str) -> str:
    """Alerts are stored in the rules' words; people read "risk of leaving", not "churn" (and no "signal(s)")."""
    alert = re.sub(r"\b1 (signal|point)\(s\)", r"1 \1", alert).replace("(s)", "s").replace("follow-ups", "action items")
    return (alert.replace("Churn risk", "Risk of leaving").replace("churn risk", "risk of leaving")
            .replace("scores churn", "scores the risk of leaving").replace("quoted churn reasons", "quoted reasons for leaving"))


KIND = {"churn_reasons": "Why they might leave", "upsell_signals": "Upsell signal", "objections": "Complaint or concern",
        "action_items": "Action item"}


def item_name(r: CallResult) -> str:
    """The Monday item for a call, as people will see it on the board. Shared with the approve preview."""
    i = r.insight
    return f"{CLIENTS[r.client_id].name}: {r.id} (risk of leaving {i.churn_risk:.0%}, {i.sentiment})"[:250]


def risk_level(r: CallResult) -> str:
    """High at or over the call's alert line, Medium from half of it (where rules.py starts doubting a low score)."""
    line = RULES["churn_alert_min"] if r.churn_min is None else r.churn_min
    return "High" if r.insight.churn_risk >= line else "Medium" if r.insight.churn_risk >= line / 2 else "Low"


# Board columns CallSight fills, matched by title: create them once with `python tools/monday_setup.py`. A board
# without them still gets the item, subitems and report. Never a people column: nobody on the board is assigned.
def columns(r: CallResult) -> dict[str, object]:
    i = r.insight
    upsell = sum(c.kind == "upsell_signals" and (c.found or not RULES["unsupported_quote_review"]) for c in r.checks)
    return {"Sentiment": {"label": i.sentiment.title()}, "Risk": {"label": risk_level(r)},
            "Risk of leaving %": round(i.churn_risk * 100), "Upsell signals": upsell, "Action items": len(i.action_items),
            "Account manager": CLIENTS[r.client_id].account_manager,
            "Call date": {"date": date.fromtimestamp(r.created or time.time()).isoformat()}, "Summary": {"text": i.summary}}


def column_text(v) -> str:
    return str(v["label"] if "label" in v else v.get("date") or v.get("text", "")) if isinstance(v, dict) else str(v)


def subitems(r: CallResult) -> list[dict]:
    """One per follow-up: who (the person's name when known, else the side: "Acme Leads" or the client), task, due."""
    side = {"us": "Acme Leads", "client": CLIENTS[r.client_id].name}

    def who(a) -> str:
        name = r.speakers.get(a.speaker or "", a.speaker) or ""
        return side[a.owner] if not name or re.fullmatch(r"(Speaker|Person) \d+", name) else name
    return [{"who": who(a), "task": a.task, "due": a.due, "side": a.owner} for a in r.insight.action_items]


def subitem_names(r: CallResult) -> list[str]:
    return [f"[{x['who']}] {x['task']}" + (f" (due {x['due']})" if x["due"] else "") for x in subitems(r)]


def preview(r: CallResult) -> dict:
    """What approving this call would write to Monday, built by the same functions that write it. Columns: only the
    ones the board has (read once per process if Monday is on, and refreshed by every write)."""
    global _columns_read
    if not _columns_read and os.getenv("MONDAY_API_TOKEN") and os.getenv("MONDAY_CALLS_BOARD_ID"):
        _columns_read = True
        _monday("preview", requests.post)  # ponytail: once per process, blocks that one request up to 15 s if Monday is slow
    return {"item": item_name(r), "subitems": subitems(r), "subitem_names": subitem_names(r), "update": report_parts(r),
            "columns": [[t, column_text(v)] for t, v in columns(r).items() if t in _board_columns]}


_board_columns: dict[str, str] = {}  # title -> column id, refreshed by every Monday write (ponytail: no TTL needed)
_columns_read = False


def _values(r: CallResult, name: bool = False) -> str:
    """The call's column values for this board, keyed by column id, as the JSON string Monday wants."""
    vals = {_board_columns[t]: v for t, v in columns(r).items() if t in _board_columns}
    return json.dumps(vals | ({"name": item_name(r)} if name else {}))


def _monday(what: str, post):
    """A gql(kind, **variables) for the configured board, or None if Monday is off or the board isn't safe to write.
    Creating items can email a board's subscribers, so write only if every subscriber is on the allowlist."""
    token = os.getenv("MONDAY_API_TOKEN")
    board = os.getenv("MONDAY_TASKS_BOARD_ID" if what == "task" else "MONDAY_CALLS_BOARD_ID") or os.getenv("MONDAY_CALLS_BOARD_ID")
    if not (token and board):
        return None
    headers = {"Authorization": token, "API-Version": "2024-10"}
    allowed = set(filter(None, os.getenv("MONDAY_ALLOWED_SUBSCRIBERS", "").split(",")))
    try:
        resp = post(MONDAY, timeout=15, headers=headers,
                    json={"query": "query ($b: [ID!]) { boards(ids: $b) { subscribers { id } columns { id title } } }",
                          "variables": {"b": [board]}}).json()
        subs = {str(u["id"]) for u in resp["data"]["boards"][0]["subscribers"]}
        if what != "task":  # the calls board's columns, for the item and the approve preview
            _board_columns.clear()
            _board_columns.update({c["title"]: c["id"] for c in resp["data"]["boards"][0].get("columns") or []})
    except Exception as e:
        log.warning("monday subscriber check failed, not writing %s: %r", what, e)
        return None
    if not allowed or subs - allowed:
        log.warning("monday board %s has subscribers outside MONDAY_ALLOWED_SUBSCRIBERS; not writing %s", board, what)
        return None

    def gql(kind, **variables):
        resp = post(MONDAY, timeout=15, headers=headers, json={"query": MUTATIONS[kind], "variables": variables | (
            {"board": board} if kind in ("item", "columns") else {})}).json()
        return str(next(iter(resp["data"].values()))["id"])
    return gql


def monday_task(name: str, body: str, *, post=requests.post) -> str | None:
    """One item (a task from a voice command) on the tasks board; the person goes in the name, never a people column."""
    if not (gql := _monday("task", post)):
        return None
    try:
        item = gql("item", name=name[:250], cols="{}")
        gql("update", item=item, body=f"<p>{escape(body)}</p>")
        return item
    except Exception as e:
        log.warning("monday task failed: %r", e)
        return None


def monday_update(item: str, lines: list[str], *, post=requests.post) -> bool:
    """An update (a comment) on an existing item: a follow-up ticked off, or the call re-approved after changes."""
    if not (gql := _monday(f"update on {item}", post)):
        return False
    try:
        gql("update", item=item, body="".join(f"<p>{escape(x)}</p>" for x in lines))
        return True
    except Exception as e:
        log.warning("monday update on %s failed: %r", item, e)
        return False


def monday_columns(r: CallResult, *, post=requests.post) -> bool:
    """Re-approved after corrections: bring the item's name and columns in step with the corrected call."""
    if not r.monday_item_id or not (gql := _monday(f"columns on {r.monday_item_id}", post)):
        return False
    try:
        gql("columns", item=r.monday_item_id, cols=_values(r, name=True))
        return True
    except Exception as e:
        log.warning("monday columns on %s failed: %r", r.monday_item_id, e)
        return False


def board_url() -> str | None:
    """Link to the board for people (MONDAY_BOARD_URL, e.g. https://acct.monday.com/boards/123), if Monday is on."""
    return os.getenv("MONDAY_BOARD_URL") if os.getenv("MONDAY_API_TOKEN") and os.getenv("MONDAY_CALLS_BOARD_ID") else None


def tasks_board_url() -> str | None:
    """Link to the voice tasks board: MONDAY_TASKS_BOARD_ID in place of the calls board's id in MONDAY_BOARD_URL."""
    url, calls, tasks = board_url(), os.getenv("MONDAY_CALLS_BOARD_ID"), os.getenv("MONDAY_TASKS_BOARD_ID")
    return url.replace(f"/boards/{calls}", f"/boards/{tasks}") if url and tasks else url


def to_monday(r: CallResult, *, post=requests.post) -> str | None:
    if not (gql := _monday(r.id, post)):
        return None
    try:
        item = gql("item", name=item_name(r), cols=_values(r))
    except Exception as e:
        log.warning("monday item for %s failed: %r", r.id, e)
        return None
    try:  # the item exists now: a failed subitem/update is logged, not retried into a duplicate item
        for name in subitem_names(r):
            gql("subitem", parent=item, name=name)
        gql("update", item=item, body="".join(f"<p>{escape(x)}</p>" for x in report(r)))
    except Exception as e:
        log.warning("monday item %s incomplete: %r", item, e)
    return item


def ghl_clients() -> list[str]:
    """Our client ids that have a GHL contact, when GHL is on (the approve window says a note will go there)."""
    return sorted(json.loads(os.getenv("GHL_CONTACTS") or "{}")) if os.getenv("GHL_API_KEY") else []


def to_ghl(r: CallResult, *, post=requests.post) -> bool:
    return ghl_note(r.client_id, f"Call {r.id}\n" + "\n".join(report(r)), post=post)


def ghl_note(client_id: str, body: str, *, post=requests.post) -> bool:
    """A note on the client's GHL contact. GHL_CONTACTS maps our client ids to contact ids, e.g. {"C-03": "abc"}."""
    contact = json.loads(os.getenv("GHL_CONTACTS") or "{}").get(client_id)
    if not (os.getenv("GHL_API_KEY") and contact):
        return False
    try:
        post(f"{GHL}/contacts/{contact}/notes", timeout=15, json={"body": body},
             headers={"Authorization": f"Bearer {os.getenv('GHL_API_KEY')}", "Version": os.getenv("GHL_API_VERSION", "v3")}
             ).raise_for_status()
        return True
    except Exception as e:
        log.warning("ghl note for %s failed: %r", client_id, e)
        return False
