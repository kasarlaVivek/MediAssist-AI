"""Offline suggestions for fictional notes. Never modifies the hash-bound draft."""
from functools import lru_cache
import hashlib
import json
import re
from threading import Lock

from backend.app.core.config import ROOT
from ml.clinical.schemas import Symptom
from ml.clinical.extract import ALIASES

MODEL = ROOT / "artifacts/models/note_assistant/qwen2.5-0.5b-instruct-q4_k_m.gguf"
DIGEST = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
LOCK = Lock()
SITES = dict(ALIASES.values())
LABELS = tuple(SITES)
# Require literal support for the proposed topic. Never infer presence, timing or severity.
CUES = {
    "breast_pain": ("breast hurts", "breast aches", "sore breast", "pain in my breast"),
    "axillary_lump": ("lump under my arm", "armpit lump"),
    "breast_lump": ("lump in my breast", "lump in the breast"),
    "fatigue": ("tired", "exhausted", "tiredness"),
    "fever": ("feverish",),
}


@lru_cache(maxsize=1)
def load_model():
    from llama_cpp import Llama
    with MODEL.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Model integrity failure")
    return Llama(model_path=str(MODEL), n_ctx=1024, n_threads=3, n_batch=256,
                 verbose=False, use_mmap=True, seed=0)


def classify(text):
    from llama_cpp import LlamaGrammar
    options = {label.replace("_", " "):label for label in LABELS}
    grammar = LlamaGrammar.from_string(
        "root ::= " + " | ".join(json.dumps(k) for k in [*options, "unknown"]), verbose=False)
    prompt = (
        "<|im_start|>system\nExtract the single symptom mentioned in the note, even if denied. "
        "Output only its name. Never diagnose. Use unknown for multiple or unrelated symptoms. "
        "Choose from: " + ", ".join(options) + ", unknown.<|im_end|>\n"
        "<|im_start|>user\nI am always tired.<|im_end|>\n<|im_start|>assistant\nfatigue<|im_end|>\n"
        "<|im_start|>user\nMy left breast aches.<|im_end|>\n<|im_start|>assistant\nbreast pain<|im_end|>\n"
        "<|im_start|>user\nI do not have a fever.<|im_end|>\n<|im_start|>assistant\nfever<|im_end|>\n"
        "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n")
    answer = load_model().create_completion(prompt, grammar=grammar, max_tokens=10,
                                            temperature=0)["choices"][0]["text"].strip()
    return options.get(answer)


def suggest(note):
    text = " ".join(note["text"].lower().split())
    if "<|" in text or len(text.encode("utf-8")) > 300:
        return None
    mentions = {label for alias, (label, _) in ALIASES.items()
                if re.search(r"\b" + re.escape(alias) + r"\b", text)}
    mentions.update(label for label, cues in CUES.items()
                    if any(re.search(r"\b" + re.escape(cue) + r"\b", text) for cue in cues))
    if len(mentions) != 1:
        return None
    label = classify(text)
    if label not in mentions:
        return None
    site = SITES[label]
    return Symptom(concept=label, site=site, presence="unknown", source=note["source"],
                   laterality="not_applicable" if site=="general" else "unknown").model_dump(mode="json")


def assistance(draft):
    pending = [r for r in draft["candidates"] if r["origin"] == "note" and not r["candidate"]]
    result = {"status": "parsed", "suggestions": {}}
    if not pending:
        return result
    if not LOCK.acquire(blocking=False):
        return {"status":"busy", "suggestions":{}}
    result["status"] = "manual"
    try:
        for row in pending[:6]:
            suggestion = suggest(row["source_note"])
            if suggestion:
                result["status"] = "suggested"
                result["suggestions"][row["candidate_id"]] = suggestion
    except Exception:
        # Missing optional runtime, damaged weights or inference errors must never block review.
        result["status"] = "unavailable"
    finally:
        LOCK.release()
    return result
