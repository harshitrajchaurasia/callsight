"""Add CallSight's columns to the Monday calls board (MONDAY_CALLS_BOARD_ID), once. Safe to re-run: existing titles
are skipped. --backfill also fills them on items already sent (calls in the database with a Monday item).

    python tools/monday_setup.py [--backfill]

Same safety as the app: it writes only if every board subscriber is on MONDAY_ALLOWED_SUBSCRIBERS. Status labels get
fixed colours here (green = good, red = bad); a label Monday hasn't seen is still created on first use.
"""
import json
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from callsight import sinks, store  # noqa: E402

# Monday status colour by label index: 0 orange, 1 green, 2 red, 3 blue (checked against labels_colors after creating)
COLUMNS = [("Risk", "status", {"labels": {"1": "Low", "0": "Medium", "2": "High"}}),
           ("Sentiment", "status", {"labels": {"1": "Positive", "3": "Neutral", "0": "Frustrated", "2": "Angry"}}),
           ("Risk of leaving %", "numbers", None), ("Upsell signals", "numbers", None), ("Action items", "numbers", None),
           ("Account manager", "text", None), ("Call date", "date", None), ("Summary", "long_text", None)]


def gql(query: str, **variables) -> dict:
    resp = requests.post(sinks.MONDAY, timeout=20, json={"query": query, "variables": variables},
                         headers={"Authorization": os.environ["MONDAY_API_TOKEN"], "API-Version": "2024-10"}).json()
    if "errors" in resp or "error_message" in resp:
        raise SystemExit(f"Monday said: {resp.get('errors') or resp.get('error_message')}")
    return resp["data"]


def main() -> None:
    board = os.getenv("MONDAY_CALLS_BOARD_ID")
    if not sinks._monday("setup", requests.post):  # same subscriber allowlist check as every app write
        raise SystemExit("Not writing: Monday is off, or the board has subscribers outside MONDAY_ALLOWED_SUBSCRIBERS.")
    have = {c["title"] for c in gql("query ($b: [ID!]) { boards(ids: $b) { columns { title } } }", b=[board])["boards"][0]["columns"]}
    for title, kind, defaults in COLUMNS:
        if title in have:
            print(f"have    {title}")
            continue
        gql("mutation ($b: ID!, $t: String!, $k: ColumnType!, $d: JSON) { create_column (board_id: $b, title: $t, "
            "column_type: $k, defaults: $d) { id } }", b=board, t=title, k=kind, d=json.dumps(defaults) if defaults else None)
        print(f"created {title} ({kind})")
    for c in gql("query ($b: [ID!]) { boards(ids: $b) { columns { title type settings_str } } }", b=[board])["boards"][0]["columns"]:
        if c["type"] == "status" and c["title"] in ("Risk", "Sentiment"):
            s = json.loads(c["settings_str"])
            print(f"colours {c['title']}: " + ", ".join(f"{s['labels'][k]}={s.get('labels_colors', {}).get(k, {}).get('color')}"
                                                      for k in sorted(s["labels"]) if s["labels"][k]))
    if "--backfill" in sys.argv:
        conn = store.connect()
        for (call_id,) in conn.execute("SELECT id FROM calls ORDER BY created"):
            r = store.get(conn, call_id)
            if r.monday_item_id:
                print(f"filled  {call_id} -> item {r.monday_item_id}: {sinks.monday_columns(r)}")


if __name__ == "__main__":
    main()
