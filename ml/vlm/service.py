"""Phase 4.2: plain-language VLM output, validated and wrapped by Python."""
import re
import unicodedata

from ml.explainability.inputs import load_valid_image
from .adapter import read_config

WARNING = ("Research only. Generated text may be inaccurate or hallucinated. "
           "Modality is user-declared, not verified. Not a clinical diagnosis.")
PROMPT_VERSION = "phase4.2"
QUESTIONS = (
    "What colors are visible in the image?",
    "How are the visible structures arranged?",
    "What visible textures or patterns can you describe?",
    "Is the image sufficiently clear to describe visible structures?",
)
# The scope is unchanged: image appearance only, no clinical inference.
SCOPE = (
    "Describe only visible image appearance (color, shape, texture, arrangement, clarity). "
    "Do not infer disease, tissue or cell identity, diagnosis, treatment, or unseen findings. "
    "If you cannot tell from the image, reply Unknown. "
)
DESCRIPTION_PROMPT = SCOPE + "Describe this image in one or two short sentences. Plain text only."
QUESTION_PROMPTS = {
    QUESTIONS[0]: "Which colors can you see? List only visible color names, no interpretation. If unclear, reply Unknown.",
    QUESTIONS[1]: SCOPE + "How are the visible structures arranged? Answer in one short sentence.",
    QUESTIONS[2]: SCOPE + "What visible textures or patterns are present? Answer in one short sentence.",
    QUESTIONS[3]: SCOPE + "Is the image clear enough to describe visible structures? Answer Yes, No, or Unknown, optionally with one brief visual reason.",
}
# Same conservative screen as 4.1, expanded for a few diagnosis/inference terms.
# This is heuristic, not a clinical safety classifier or factuality validator.
UNSUPPORTED_TEXT = re.compile(
    r"\b(cancer\w*|carcinoma\w*|malignan\w*|benign|diagnos\w*|tumou?r\w*|metasta\w*|"
    r"treatment|therapy|therapeutic|prognos\w*|chemotherapy|radiotherapy|biopsy|stage\s*[0-9iv]+|"
    r"medication|prescri\w*|patient|recommend\w*|disease|invasion|invasive|lymphoma|sarcoma|"
    r"adenoma|dysplasia|neoplas\w*|necrosis|metaplasi\w*|hyperplasi\w*|"
    r"atypia|mitos\w*|inflamm\w*|patholog\w*|infection|lesion\w*|grade\s*[0-9iv]+)\b", re.I)
COLOR_TEXT = re.compile(
    r"\b(pink|purple|violet|lavender|magenta|lilac|mauve|red|rose|blue|white|black|gr[ae]y|"
    r"brown|beige|cream|tan|yellow|orange|green|cyan|teal|maroon|burgundy|off-white|"
    r"colorless|colourless)\b", re.I)
ABSTAIN = re.compile(
    r"^(?:unknown|unclear|not sure|unsure|I (?:do not|don't) know|I am not sure|I'm not sure|cannot tell|can't tell|unable to tell|"
    r"insufficient (?:visible )?(?:evidence|detail|information)|"
    r"not enough (?:visible )?(?:detail|information|evidence)|"
    r"(?:(?:I|we)\s+)?(?:cannot|can't|am unable to|am not able to|unable to)\s+"
    r"(?:tell|determine|identify|describe|see|discern|answer)(?:\s+[^.!?]{1,100})?)"
    r"[.!?]*$", re.I)
ECHO = re.compile(r"\b(?:question\s*:|answer\s+only|plain text only|return (?:only|exactly)|"
                  r"describe this image|visible answer|visible detail|as an ai|"
                  r"insert (?:answer|text)|placeholder|your answer here)\b", re.I)
LIMITATIONS = ["Model-generated visual observations are unverified and limited to the supplied image."]
MAX_CHARS = {"describe": 600, "ask": 300}
RETRYABLE = frozenset({"empty_output", "unsupported_format", "placeholder_or_prompt_echo",
                       "no_visible_answer", "output_too_long", "token_limit_reached"})


def validate_response(raw, task, question=None, token_limit_reached=False):
    """Validate complete generated text, without extracting or inventing content."""
    if task not in ("describe", "ask"):
        raise ValueError("Unknown task.")
    if not isinstance(raw, str):
        return None, "invalid_output_type"
    if len(raw) > 12000:
        return None, "oversized_raw_output"
    raw = unicodedata.normalize("NFKC", raw)
    # Screen the complete text before any formatting handling. Do not decode escaped
    # strings, extract fragments or retry obfuscated content.
    if UNSUPPORTED_TEXT.search(raw):
        return None, "restricted_content"
    if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} and c not in "\n\r\t" for c in raw):
        return None, "unsafe_text_encoding"
    if "\\" in raw or "<" in raw or ">" in raw:
        return None, "unsafe_text_encoding"
    text = " ".join(raw.split())
    if not text:
        return None, "empty_output"
    if token_limit_reached:
        return None, "token_limit_reached"
    if len(text) > MAX_CHARS[task]:
        return None, "output_too_long"
    # Do not treat JSON, code, role markers or prompt echoes as actual observations.
    if any(c in text for c in ("{", "}", "```")) or text.startswith("["):
        return None, "unsupported_format"
    key = "observations" if task == "describe" else "answer"
    empty = [] if task == "describe" else ""
    if ABSTAIN.fullmatch(text.replace("’", "'")):
        return {"status": "insufficient_evidence", key: empty,
                "limitations": ["Model reported insufficient visible evidence."],
                "limitations_source": "application"}, "accepted"
    if text.endswith("?") or re.match(r"^(?:question|user|assistant|system)\s*:", text, re.I) or ECHO.search(text) or re.fullmatch(r"(?:answer|description|observation|text|n/?a|none|\.\.\.)[.!:]?", text, re.I):
        return None, "placeholder_or_prompt_echo"
    if task == "ask" and question == QUESTIONS[0] and not COLOR_TEXT.search(text):
        return None, "no_visible_answer"
    if not any(c.isalpha() for c in text) or (task == "describe" and len(text.split()) < 2):
        return None, "no_visible_answer"
    # Preserve the whole validated observation. Python constructs the stable JSON.
    return {"status": "answered", key: [text] if task == "describe" else text,
            "limitations": list(LIMITATIONS), "limitations_source": "application"}, "accepted"


def parse_response(raw, task, question=None):
    """Result-only plain-text validator."""
    return validate_response(raw, task, question)[0]


def _retry_prompt(task, question):
    if task == "describe":
        return SCOPE + "In a brief sentence, describe the visible shapes and colors. Reply Unknown if unclear."
    # Fresh prompt only; never include the prior rejected text.
    return QUESTION_PROMPTS[question] + " Keep the response brief. No extra explanation."


def analyze(adapter, path, modality, task, question=None, config=None):
    cfg = config or read_config()
    if task not in ("describe", "ask"):
        raise ValueError("Unknown task.")
    image = load_valid_image(path, cfg, modality)
    base = {"task": task, "modality_declared": modality, "image_size": list(image.size),
            "warning": WARNING, "prompt_version": PROMPT_VERSION,
            "output_format": "python_structured_plain_text"}
    if task == "ask":
        base["question"] = question
        if question not in QUESTIONS:
            return {**base, "source": "policy", "status": "unsupported_question",
                    "answer": "", "limitations": ["Select one of the observation-only questions."],
                    "limitations_source": "application", "allowed_questions": list(QUESTIONS),
                    "attempt_count": 0, "attempts": []}
    elif question is not None:
        raise ValueError("Description does not take a question.")
    prompt = DESCRIPTION_PROMPT if task == "describe" else QUESTION_PROMPTS[question]
    cap_key = "description_max_new_tokens" if task == "describe" else (
        "color_max_new_tokens" if question == QUESTIONS[0] else "vqa_max_new_tokens")
    cap = int(cfg[cap_key])
    attempts = []
    for attempt in range(1, 3):
        raw, metadata = adapter.generate(image, prompt, max_new_tokens=cap)
        parsed, reason = validate_response(raw, task, question, metadata.get("token_limit_reached", False))
        attempts.append({"attempt": attempt, "validation": reason,
                         "response_chars": len(raw) if isinstance(raw, str) else None,
                         "max_new_tokens": cap, "generated_tokens": metadata.get("generated_tokens"),
                         "token_limit_reached": metadata.get("token_limit_reached"),
                         "generation_seconds": metadata.get("generation_seconds"),
                         "peak_allocated_mib": metadata.get("peak_allocated_mib")})
        if parsed is not None or reason not in RETRYABLE or attempt == 2:
            break
        prompt = _retry_prompt(task, question)
    times = [a["generation_seconds"] for a in attempts]
    peaks = [a["peak_allocated_mib"] for a in attempts]
    diagnostics = {"attempt_count": len(attempts), "attempts": attempts,
                   "total_generation_seconds": round(sum(times), 3) if all(t is not None for t in times) else None,
                   "peak_allocated_mib": max(peaks) if all(p is not None for p in peaks) else None,
                   "model": metadata}
    if parsed is None:
        return {**base, "source": "model_output_gate", "status": "invalid_or_unsupported_output",
                ("observations" if task == "describe" else "answer"): [] if task == "describe" else "",
                "limitations": ["Output did not satisfy the restricted observation contract."],
                "limitations_source": "application", "rejection_reason": reason, **diagnostics}
    return {**base, "source": "medgemma", **parsed, **diagnostics}
