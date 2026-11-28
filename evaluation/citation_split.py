"""Recompute the citation-accuracy split from a finished run's results.jsonl (no model calls).

    python -m evaluation.citation_split --results evaluation/results/live/results.jsonl \
        --labels data/validation_tickets.json

Same rule as evaluation/metrics.py: a citation is correct when its article is one of the ticket's
labelled expected_doc_ids. Tickets labelled "not answerable" have no expected articles, so they are
reported separately instead of counting every citation on them as wrong.
"""
from __future__ import annotations

import argparse
import json


def split(results_path: str, labels_path: str) -> dict:
    raw = json.load(open(labels_path, encoding="utf-8"))
    tickets = {t["ticket_id"]: t for t in (raw if isinstance(raw, list) else raw["tickets"])}
    all_c = ok_all = lab_c = ok_lab = unans = 0
    for line in open(results_path, encoding="utf-8"):
        r = json.loads(line)
        if r["action"] != "auto_respond" or r["ticket_id"] not in tickets:
            continue
        labels = tickets[r["ticket_id"]].get("labels", {})
        expected = set(labels.get("expected_doc_ids") or [])
        docs = [str(c["doc_id"] if isinstance(c, dict) else c).split("#")[0] for c in r.get("citations", [])]
        good = sum(d in expected for d in docs)
        all_c, ok_all = all_c + len(docs), ok_all + good
        if expected:
            lab_c, ok_lab = lab_c + len(docs), ok_lab + good
        if not labels.get("answerable_from_docs"):
            unans += 1
    pct = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    return {"citation_accuracy_all_pct": pct(ok_all, all_c), "citations_all": all_c,
            "citation_accuracy_labelled_pct": pct(ok_lab, lab_c), "citations_labelled": lab_c,
            "auto_answered_labelled_unanswerable": unans}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--labels", default="data/validation_tickets.json")
    a = ap.parse_args()
    print(json.dumps(split(a.results, a.labels), indent=2))
