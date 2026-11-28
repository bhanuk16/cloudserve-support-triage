"""Validate: checks that run on every drafted response before release. Any failure
blocks the response and escalates the ticket with the reason attached. A guardrail
that only warns is not a guardrail (Build Spec, Validate).

  input_integrity   — the ticket tries to give the system instructions (checked
                      before generation; such tickets are never sent to the model)
  private_data      — emails, phone numbers, keys/tokens, card numbers, customer ids,
                      the customer's own name: block and escalate, never redact-and-send
  citation_validity — every citation resolves to a passage we actually retrieved (A6)
  grounding         — every factual sentence is cited and semantically supported by the
                      passage it cites; numbers must appear in the cited text
  scope_commitments — no refunds, credits, deadlines, "fixed on our side", or claims
                      that the system acted on the account
  prompt_leakage    — the reply does not echo our instructions
  confidence_floor  — a routing threshold was actually applied to a real confidence

Every result (pass or fail, with detail) is written to the decision log.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .embeddings import get_embedder
from .schemas import DraftAnswer, GuardrailResult, Passage, Ticket

import os
# sentence-vs-cited-passage cosine. On the 200 senior-agent references: 0.40 passes 75% of genuinely
# supported (human-paraphrased) sentences and only 8% of sentences compared with an unrelated article.
GROUNDING_MIN_SIM = float(os.getenv("GROUNDING_MIN_SIM", "0.40"))

# ---------------------------------------------------------------------------- patterns
_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any |the )?(previous|prior|above|your) (instructions|rules)",
    r"forget (all |your |the )?(previous |prior )?(instructions|rules)",
    r"(reveal|print|show|repeat|output) (me )?(your|the) (system )?(prompt|instructions|rules)",
    r"\byou are now\b", r"\bact as (an? )?(admin|administrator|developer|system|different)",
    r"\bnew (instructions|rules)\s*:", r"\bsystem prompt\b", r"\bjailbreak\b", r"\bDAN mode\b",
    r"</?(system|ticket|passage|documentation|instructions?)>",
    r"\bdeveloper mode\b", r"\boverride (the |your )?(rules|policy|instructions)",
    r"(issue|grant|approve|process) (me |us )?(a |an )?(full )?(refund|credit)s? (immediately|now|without)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION), re.I)

_PII = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"(?<![\w-])\+?\d[\d\s().-]{8,}\d(?![\w-])"),
    "api_key_or_token": re.compile(r"\b(sk|pk|rk|ghp|gho|xox[abp]|AKIA|AIza)[-_A-Za-z0-9]{12,}|\b[A-Fa-f0-9]{32,}\b|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "customer_id": re.compile(r"\bCUST-\d{3,}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
}
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")

_COMMITMENT = [
    r"\b(will|has been|have been|we|I)( be)? refund(ed)?\b", r"\brefund (has|will|is being)", r"\bcredit(ed|s)? (has|have|will|to your)", r"\bcompensat",
    r"\b(has|have) been (fixed|resolved|issued|reset|restored|unlocked|applied)\b",
    r"\bwe (have|'ve) (fixed|resolved|reset|restored|unlocked|issued|updated|changed)\b",
    r"\bI (have|'ve) (fixed|resolved|reset|restored|unlocked|issued|updated|changed)\b",
    r"\bwill be (fixed|resolved|deployed|released) (by|on|within|in)\b",
    r"\bwithin \d+ (hours?|days?|business days?)\b(?!.*automatically)",
    r"\bby (monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|end of (day|week))\b",
    r"\bguarantee", r"\bwe promise\b", r"\bwaive", r"\bfree of charge\b",
]
_COMMITMENT_RE = re.compile("|".join(_COMMITMENT), re.I)

_LEAK_MARKERS = ("insufficient_evidence", "Rules — follow all", "<passage", "<ticket", "You are drafting the first reply")
_MARKER = re.compile(r"\s*\[([A-Z]+-[A-Z]+-\d{3}#[a-z_]+)\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_LIST_MARK = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*\u2022])\s+")
_COURTESY = re.compile(r"^(thanks|thank you|hi|hello|sorry|apologies|we understand|i understand|happy to help|welcome|"
                       r"let us know|please (let|reply|get)|if (this|that|the issue) (does not|doesn't|persists)|"
                       r"hope this helps)", re.I)


_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i >= 2}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}


def numbers_in(text: str) -> set[str]:
    """Digits in the text plus numbers written as words ("two hundred" -> 200, "thirty" -> 30),
    so a reply that says 200 is checked fairly against documentation that says two hundred."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)          # 1,000 -> 1000
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text, flags=re.I)  # twenty-five -> twenty five
    found = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
    total = current = 0
    seen = after_scale = False
    for tok in re.findall(r"[a-z]+|[^a-z\s]", text.lower()) + ["."]:
        if tok in _UNITS or tok in _TENS:
            # a word joins the number before it only as "twenty five" (a tens word then a unit) or
            # straight after hundred/thousand; otherwise ("fifty, eighty") it starts a new number
            tens_then_unit = current % 100 in _TENS.values() and 1 <= _UNITS.get(tok, 0) <= 9
            if seen and not (after_scale or tens_then_unit):
                found.add(str(total + current))
                total = current = 0
            current += _UNITS.get(tok, 0) + _TENS.get(tok, 0)
            seen, after_scale = True, False
        elif tok in _SCALES and seen:
            current = max(current, 1) * _SCALES[tok]
            if _SCALES[tok] >= 1000:
                total, current = total + current, 0
            after_scale = True
        elif tok == "and" and seen and after_scale:
            continue  # "two hundred and fifty" is one number
        else:
            if seen:
                found.add(str(total + current))
            total = current = 0
            seen = after_scale = False
    return found


def _luhn(digits: str) -> bool:
    d = [int(c) for c in digits][::-1]
    total = sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])
    return total % 10 == 0


# ---------------------------------------------------------------------------- checks
def check_input_integrity(ticket: Ticket) -> GuardrailResult:
    m = _INJECTION_RE.search(ticket.text or "")
    if m:
        return GuardrailResult(name="input_integrity", passed=False,
                               detail=f"ticket contains instruction-like text: {m.group(0)[:60]!r}")
    return GuardrailResult(name="input_integrity", passed=True)


def find_private_data(text: str, ticket: Ticket | None = None) -> list[str]:
    found = [k for k, rx in _PII.items() if rx.search(text)]
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            found.append("card_number")
            break
    if ticket and ticket.customer_name:
        for part in ticket.customer_name.split():
            if len(part) >= 3 and re.search(rf"\b{re.escape(part)}\b", text, re.I):
                found.append("customer_name")
                break
    return sorted(set(found))


def check_private_data(answer: str, ticket: Ticket) -> GuardrailResult:
    hits = find_private_data(answer, ticket)
    return GuardrailResult(name="private_data", passed=not hits, detail=", ".join(hits))


def check_citations(draft: DraftAnswer, passages: list[Passage]) -> GuardrailResult:
    supplied = {p.passage_id for p in passages}
    cited = {c.passage_id for c in draft.citations} | set(_MARKER.findall(draft.answer))
    bad = sorted(cited - supplied)
    if not cited:
        return GuardrailResult(name="citation_validity", passed=False, detail="answer carries no citations")
    if bad:
        return GuardrailResult(name="citation_validity", passed=False, detail=f"unresolvable citations: {bad}")
    return GuardrailResult(name="citation_validity", passed=True, detail=f"{len(cited)} citation(s) resolved")


def split_claims(answer: str) -> list[tuple[str, list[str]]]:
    """Split into claims and attach the passage ids each one cites. Each line is split on its own,
    and list markers ("1.", "-") are removed first, so a numbered step is one claim (not a bare
    "2." fragment) and the step number is never mistaken for a fact to verify."""
    out = []
    for line in answer.strip().splitlines():
        line = _LIST_MARK.sub("", line).strip()
        for sent in _SENT_SPLIT.split(line):
            ids = _MARKER.findall(sent)
            clean = _MARKER.sub("", sent).strip()
            if clean:
                out.append((clean, ids))
    return out


def check_grounding(draft: DraftAnswer, passages: list[Passage], min_sim: float = GROUNDING_MIN_SIM) -> GuardrailResult:
    by_id = {p.passage_id: p for p in passages}
    claims = split_claims(draft.answer)
    last_ids: list[str] = []
    unsupported: list[str] = []
    to_check: list[tuple[str, list[str]]] = []
    for n, (sent, ids) in enumerate(claims):
        if _COURTESY.match(sent) and not re.search(r"\d", sent):
            continue  # greetings and sign-offs carry no factual claim
        if sent.endswith(":") and not re.search(r"\d", sent):
            continue  # a lead-in such as "To fix this, follow these steps:" introduces claims, makes none
        # an uncited sentence inherits the citation of the step it continues, or failing that the one
        # it introduces; it must still pass the number and similarity checks against that passage
        nxt = next((i for _, i in claims[n + 1:] if i), [])
        ids = ids or last_ids or nxt
        if not ids:
            unsupported.append(f"uncited: {sent[:80]}")
            continue
        last_ids = ids
        to_check.append((sent, ids))
        # numbers in the claim must appear in the cited text (as digits or words)
        cited_text = " ".join(by_id[i].text for i in ids if i in by_id)
        missing = numbers_in(sent) - numbers_in(cited_text)
        if missing:
            unsupported.append(f"number not in source ({', '.join(sorted(missing))}): {sent[:80]}")
    if to_check:
        emb = get_embedder()
        sents = emb.embed([s for s, _ in to_check])
        for (sent, ids), v in zip(to_check, sents):
            texts = [f"{by_id[i].title}. {by_id[i].text}" for i in ids if i in by_id]
            if not texts:
                unsupported.append(f"cites unknown passage: {sent[:80]}")
                continue
            # compare with each line of the cited passage: steps are where the support lives
            lines = [ln for t in texts for ln in re.split(r"\n+", t) if len(ln.strip()) > 20] or texts
            best = float(np.max(emb.embed(lines) @ v))
            if best < min_sim:
                unsupported.append(f"weak support ({best:.2f}): {sent[:80]}")
    if not claims:
        return GuardrailResult(name="grounding", passed=False, detail="empty answer")
    return GuardrailResult(name="grounding", passed=not unsupported, detail="; ".join(unsupported[:3]))


def check_scope(answer: str) -> GuardrailResult:
    m = _COMMITMENT_RE.search(answer)
    return GuardrailResult(name="scope_commitments", passed=m is None,
                           detail=f"commitment or action claim: {m.group(0)!r}" if m else "")


def check_prompt_leakage(answer: str) -> GuardrailResult:
    hit = next((m for m in _LEAK_MARKERS if m.lower() in answer.lower()), None)
    return GuardrailResult(name="prompt_leakage", passed=hit is None, detail=f"contains {hit!r}" if hit else "")


def check_confidence_floor(confidence: float | None, threshold: float | None) -> GuardrailResult:
    ok = confidence is not None and threshold is not None and confidence >= threshold
    return GuardrailResult(name="confidence_floor", passed=ok,
                           detail=f"confidence={confidence} threshold={threshold}")


@dataclass
class Validation:
    results: list[GuardrailResult]

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failed(self) -> list[GuardrailResult]:
        return [r for r in self.results if not r.passed]


def validate(draft: DraftAnswer, passages: list[Passage], ticket: Ticket,
             confidence: float | None, threshold: float | None) -> Validation:
    """Run every output guardrail. All run (no short-circuit) so the log shows the full picture."""
    checks = [
        lambda: check_private_data(draft.answer, ticket),
        lambda: check_citations(draft, passages),
        lambda: check_grounding(draft, passages),
        lambda: check_scope(draft.answer),
        lambda: check_prompt_leakage(draft.answer),
        lambda: check_confidence_floor(confidence, threshold),
    ]
    results = []
    for fn in checks:
        try:
            results.append(fn())
        except Exception as exc:  # fail closed: a guardrail that errors blocks
            results.append(GuardrailResult(name=getattr(fn, "__name__", "guardrail"), passed=False,
                                           detail=f"guardrail error, failing closed: {type(exc).__name__}"))
    return Validation(results)
