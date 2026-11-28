"""Process one demo ticket and print the decision in a readable form (for the video and for reviewers).

    python -m src.demo DEMO-1                # a ticket from demo/demo_tickets.json
    python -m src.demo --body "my deployment keeps dying" --channel chat

Runs the same pipeline as the API and the harness, and writes to the same decision log
(run id "demo"), so `python -m src.decision_log --ticket DEMO-1` shows the audit trail afterwards.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

DEMO_FILE = Path(__file__).resolve().parent.parent / "demo" / "demo_tickets.json"


def _line(label: str, value: str) -> None:
    print(f"  {label:<13}{value}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Process one ticket and show the decision")
    ap.add_argument("ticket_id", nargs="?", help="id from demo/demo_tickets.json, e.g. DEMO-1")
    ap.add_argument("--body", help="ticket text, instead of a demo id")
    ap.add_argument("--channel", default="chat", choices=["email", "chat", "docs_comment", "forum"])
    a = ap.parse_args(argv)

    if a.body:
        raw = {"ticket_id": a.ticket_id or "DEMO-ADHOC", "channel": a.channel, "body": a.body}
    else:
        demos = {t["ticket_id"]: t for t in json.loads(DEMO_FILE.read_text(encoding="utf-8"))}
        if a.ticket_id not in demos:
            print(f"Unknown demo ticket. Choose one of: {', '.join(demos)}")
            return 2
        raw = demos[a.ticket_id]

    from .ingest import normalise
    from .pipeline import Pipeline

    print("Loading models ...", flush=True)
    o = Pipeline().process(normalise(raw), run_id="demo")
    bar = "=" * 72
    print(f"\n{bar}\n  TICKET {raw['ticket_id']}  ({raw['channel']})")
    print(textwrap.fill(raw["body"], 70, initial_indent="  > ", subsequent_indent="    "))
    print(bar)
    c = o.classification
    if c:
        _line("Intent", f"{c.intent.value}  ({c.intent.confidence:.0%} confident)")
        _line("Urgency", f"{c.urgency.value}  ({c.urgency.confidence:.0%})")
        if c.answerable:
            _line("Answerable", f"{c.answerable.confidence:.0%} likely from the docs")
    if o.passages:
        _line("Top source", f"{o.passages[0].passage_id}  (score {o.passages[0].score:.2f})")
    _line("ACTION", o.action.value.upper())
    print(textwrap.fill(o.reason, 70, initial_indent="  Reason       ", subsequent_indent=" " * 15))
    failed = [g for g in o.guardrails if not g.passed]
    if o.guardrails:
        _line("Guardrails", "all passed" if not failed else "BLOCKED by " + ", ".join(g.name for g in failed))
    _line("Time", f"{o.latency_ms / 1000:.1f} s")
    print(bar)
    text = o.response_text if o.action.value == "auto_respond" else (o.escalation_summary or o.response_text)
    print("  REPLY TO CUSTOMER:" if o.action.value == "auto_respond" else "  HANDOVER TO SUPPORT ENGINEER:")
    for para in text.splitlines():
        print(textwrap.fill(para, 70, initial_indent="  ", subsequent_indent="  ") if para.strip() else "")
    print(bar)
    print(f"  Audit trail:  python -m src.decision_log --ticket {raw['ticket_id']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
