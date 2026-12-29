"""Conservative full-clause extraction; no clinical inference or external service."""
import re
import unicodedata
from .schemas import Note, Symptom, Duration

ALIASES = {
    "breast lump": ("breast_lump", "breast"), "breast mass": ("breast_lump", "breast"),
    "breast pain": ("breast_pain", "breast"), "breast tenderness": ("breast_pain", "breast"),
    "breast swelling": ("breast_swelling", "breast"),
    "breast skin change": ("breast_skin_change", "breast"),
    "breast skin changes": ("breast_skin_change", "breast"),
    "nipple discharge": ("nipple_discharge", "breast"),
    "nipple change": ("nipple_change", "breast"), "nipple changes": ("nipple_change", "breast"),
    "axillary lump": ("axillary_lump", "axilla"), "underarm lump": ("axillary_lump", "axilla"),
    "fever": ("fever", "general"), "fatigue": ("fatigue", "general"),
    "unexplained weight loss": ("unexplained_weight_loss", "general"),
}
ALIAS = "|".join(re.escape(a) for a in sorted(ALIASES, key=len, reverse=True))
PATTERN = re.compile(
    r"(?:(?P<negation>no|denies|without|possible|uncertain|unknown)\s+)?"
    r"(?:(?P<laterality>left|right|bilateral)\s+)?"
    r"(?:(?P<severity>mild|moderate|severe)\s+)?"
    rf"(?P<alias>{ALIAS})"
    r"(?:\s+for\s+(?P<duration>[1-9][0-9]{0,3})\s+(?P<unit>hours?|days?|weeks?|months?|years?))?"
    r"(?:\s+(?P<progression>improving|stable|worsening))?"
    r"(?:\s*:\s*(?P<status>present|absent|unknown|not assessed))?",
    re.I,
)


def extract_note(note: Note):
    """Return a candidate or reason. Entire note must match documented grammar."""
    # Preserve the authored note in review; normalize only for matching.
    text = unicodedata.normalize("NFKC", note.text).casefold().strip()
    text = " ".join(text.split()).removesuffix(".")
    m = PATTERN.fullmatch(text)
    if not m:
        return None, "unsupported_or_complex_note"
    fields = m.groupdict()
    concept, site = ALIASES[fields["alias"]]
    neg = fields["negation"]
    status = fields["status"]
    explicit = {"no": "absent", "denies": "absent", "without": "absent",
                "possible": "unknown", "uncertain": "unknown", "unknown": "unknown"}.get(neg)
    stated = status.replace(" ", "_") if status else None
    if explicit and stated and explicit != stated:
        return None, "conflicting_presence_in_note"
    # Bare symptom names are candidates, never confirmed; no history inference.
    presence = explicit or stated or "present"
    side = fields["laterality"] or ("not_applicable" if site == "general" else "unknown")
    try:
        duration = Duration(value=int(fields["duration"]), unit=fields["unit"].rstrip("s")+"s") if fields["duration"] else None
        symptom = Symptom(concept=concept, presence=presence, site=site, laterality=side,
                          duration=duration, severity=fields["severity"] or "not_assessed",
                          progression=fields["progression"] or "not_assessed", source=note.source)
    except ValueError:
        return None, "inconsistent_note_details"
    return symptom, None
