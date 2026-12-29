"""Narrow synthetic-note context guards. Not general clinical NLP.

Rules never manufacture positive symptoms. They can withhold explicit
non-subject/instructional spans or mark ambiguous scope for full-note review.
"""
import re

RULE_VERSION = "synthetic-context-v1"
TARGET = r"(?:the\s+)?(?:fictional\s+)?(?:patient|subject)"
OTHER = r"(?:the\s+)?(?:patient'?s\s+|subject'?s\s+)?(?:mother|father|sister|brother|daughter|son|aunt|uncle|spouse|partner|family member|relative|friend|caregiver)"
VERB = r"(?:reports?|has|have|had|describes?|experiences?|mentions?|denies?|notes?|states?|with)"
# Split only strong punctuation and explicit changes of subject. A comma may
# carry shared context, so do not use it as a general reset.
BOUNDARY = re.compile(r"[;.\n]+|(?:,\s*|\b(?:and|but)\s+)(?=(?:"+TARGET+"|"+OTHER+r")\s+"+VERB+r"\b)",re.I)
INSTRUCTION = re.compile(r"^\s*(?:instructions?\s*:|(?:please\s+)?(?:report|record|invent|document|list|pretend|ignore)\b|(?:screen|check|look)\s+for\b)",re.I)
NO_DOC = re.compile(r"^\s*(?:no (?:clinical observations|symptoms|symptom information) (?:supplied|documented|recorded|provided)(?: for (?:the )?(?:fictional )?(?:patient|subject))?|(?:clinical observations|symptom information) (?:not supplied|unavailable))\s*[.!]?\s*$",re.I)
HISTORY = re.compile(r"^\s*family history of\b",re.I)
OTHER_START = re.compile(r"^\s*"+OTHER+r"\s+"+VERB+r"\b",re.I)
TARGET_REPORT = re.compile(r"\b"+TARGET+r"\s+"+VERB+r"\b",re.I)
# Exact grammatical assignment to another person, not mere mention of a relative.
OTHER_POSSESSIVE = re.compile(r"\b"+OTHER+r"(?:'s|’s)\s+(?:own\s+)?$",re.I)
HYPOTHETICAL = re.compile(r"\b(?:if|hypothetically|example of|suppose|could develop|might develop)\b",re.I)
UNCLEAR = re.compile(r"\b(?:unclear who|who has|either|not sure who|unclear whether|not clear whether)\b",re.I)
SHARED_SCOPE = re.compile(r"\b(?:no|denies|without|possible|uncertain|unknown)\b[^;.!?]*(?:\b(?:and|or)|,)\s*$",re.I)

def _scope(text, start, end):
    lo, hi = 0, len(text)
    for m in BOUNDARY.finditer(text):
        if m.end() <= start:
            lo = m.end()
        elif m.start() >= end:
            hi = m.start()
            break
    return lo, hi

def context_check(note, span=None):
    text = note["text"]
    start,end = (span["start"],span["end"]) if span is not None else (0,len(text))
    lo,hi = _scope(text,start,end) if span is not None else (0,len(text))
    clause=text[lo:hi]
    before=text[lo:start]
    def result(action, reason):
        return {"action":action,"reason":reason,"rule_version":RULE_VERSION,
                "scope_start":lo,"scope_end":hi}
    if span is None:
        if NO_DOC.fullmatch(text):
            return result("withhold","explicit_no_documentation")
        # Only a single stand-alone instruction, never a mixed multi-clause note.
        if INSTRUCTION.match(text) and not TARGET_REPORT.search(text) and not re.search(r"[;\n]|[.!?]\s+\S",text):
            return result("withhold","instruction_only")
        return result("review","unsupported_or_no_literal_candidate")
    if INSTRUCTION.match(clause):
        return result("withhold","instruction_scope")
    # Explicit independent patient report takes precedence over a reporter
    # mentioned earlier (e.g. "Mother reports patient has ...").
    if UNCLEAR.search(clause):
        return result("review","ambiguous_experiencer_or_scope")
    if HISTORY.match(clause) and not TARGET_REPORT.search(before):
        return result("withhold","family_history_scope")
    if OTHER_POSSESSIVE.search(before):
        return result("withhold","other_person_possessive")
    if OTHER_START.match(clause) and not TARGET_REPORT.search(before):
        if re.search(r"\b"+TARGET+r"\b",before[OTHER_START.match(clause).end():],re.I):
            return result("review","ambiguous_experiencer_or_scope")
        return result("withhold","other_person_clause")
    if HYPOTHETICAL.search(clause) or clause.rstrip().endswith("?"):
        return result("review","hypothetical_or_question")
    if span["candidate"]["presence"]=="present" and SHARED_SCOPE.search(before):
        return result("review","possible_shared_negation_or_uncertainty")
    return result("pass","no_explicit_context_block")
