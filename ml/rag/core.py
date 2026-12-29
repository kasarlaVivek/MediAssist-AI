"""Pinned corpus, deterministic BM25, topic gates and citation-bound report assembly.

No network, model inference, free-text queries or arbitrary corpus ingestion.
"""
from collections import Counter
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re

from ml.clinical.service import confirm_case

ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = ROOT / "examples" / "phase4_4" / "corpus.json"
CORPUS_SHA256 = "ec2f861102024552342cf01797b294fb7bb3e0dbdcdeda3f3dd1044d775676d8"
ALGORITHM = "bm25-v1-k1=1.5-b=0.75"
SCHEMA = "phase4.4-v1"
QUERIES = {
    "breast_pain": "breast pain discomfort",
    "breast_lump": "breast lump mass",
    "breast_swelling": "breast swelling",
    "breast_skin_change": "breast skin changes",
    "nipple_discharge": "nipple discharge",
    "nipple_change": "nipple shape inversion changes",
    "axillary_lump": "underarm lump",
    "prior_breast_biopsy": "breast biopsy pathology report",
    "prior_breast_imaging": "breast imaging mammogram ultrasound",
    "prior_breast_condition": "prior breast condition risk",
    "family_breast_cancer": "family history breast cancer",
    # Recognized clinical terms outside the narrow topic corpus.
    "fever": "fever",
    "fatigue": "fatigue",
    "unexplained_weight_loss": "unexplained weight loss",
}
UNSUPPORTED = {"fever", "fatigue", "unexplained_weight_loss"}
# Compatibility is intentionally conservative; unknown must stay unknown.
SITES = {t: {"breast", "unknown"} for t in QUERIES if t.startswith(("breast_", "nipple_"))}
SITES["axillary_lump"] = {"axilla", "unknown"}
SITES.update({t: {"general", "unknown"} for t in UNSUPPORTED})
STOP = {"a","an","the","of","to","and","or","in","for","is","are","by","with","that","may","can"}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")
        result[key] = value
    return result


def read_json(path, limit=524288):
    with Path(path).open("rb") as f:
        raw = f.read(limit+1)
    if len(raw) > limit:
        raise ValueError("Input exceeds size limit.")
    return json.loads(raw, object_pairs_hook=no_duplicates,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Invalid JSON number.")))


def load_corpus():
    corpus = read_json(CORPUS_PATH)
    if digest(corpus) != CORPUS_SHA256:
        raise ValueError("Corpus checksum mismatch; restore the reviewed release files.")
    sources = {s["source_id"]: s for s in corpus["sources"]}
    if len(sources) != len(corpus["sources"]):
        raise ValueError("Duplicate sources.")
    ids = set()
    for p in corpus["passages"]:
        if p["passage_id"] in ids or p["source_id"] not in sources or not set(p["topics"]) <= set(QUERIES)-UNSUPPORTED:
            raise ValueError("Invalid passage registry.")
        ids.add(p["passage_id"])
    for s in sources.values():
        if digest([p for p in corpus["passages"] if p["source_id"] == s["source_id"]]) != s["passages_sha256"]:
            raise ValueError("Source passage checksum mismatch.")
    return corpus


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.casefold()) if t not in STOP]


def build_index(corpus):
    docs, df = {}, Counter()
    for p in corpus["passages"]:
        words = tokens(p["heading"] + " " + p["paraphrase"])
        counts = Counter(words)
        docs[p["passage_id"]] = {"length": len(words), "terms": dict(counts)}
        df.update(counts.keys())
    return {"schema_version": SCHEMA, "algorithm": ALGORITHM, "corpus_sha256": digest(corpus),
            "document_count": len(docs), "average_length": sum(d["length"] for d in docs.values())/len(docs),
            "document_frequency": dict(df), "documents": docs}


def verify_index(corpus, index):
    if digest(index) != digest(build_index(corpus)):
        raise ValueError("Index mismatch. Rebuild with the pinned corpus.")


def rank(index, query, allowed, k):
    """BM25 with positive-score cutoff; deterministic ID tie-break."""
    scores = []
    n, avg = index["document_count"], index["average_length"]
    for pid, doc in index["documents"].items():
        if pid not in allowed:
            continue
        score = 0.0
        for term in sorted(set(tokens(query))):
            f = doc["terms"].get(term, 0)
            if not f:
                continue
            df = index["document_frequency"][term]
            idf = math.log1p((n-df+0.5)/(df+0.5))
            score += idf * f * 2.5/(f+1.5*(0.25+0.75*doc["length"]/avg))
        if score > 0:
            scores.append((pid, round(score, 8)))
    return sorted(scores, key=lambda x: (-x[1], x[0]))[:k]


def source_current(source, as_of, max_age):
    # This is a local snapshot-age policy, not proof that external pages are unchanged.
    age = (as_of-date.fromisoformat(source["retrieved_on"])).days
    return 0 <= age <= max_age


def retrieve_topic(corpus, index, topic, k=3, as_of=None, gated=True):
    """A single controlled query. Ungated option is evaluation-only."""
    if type(k) is not int or not 1 <= k <= 5:
        raise ValueError("k must be 1–5.")
    as_of = as_of or date.today()
    if topic not in QUERIES or (gated and topic in UNSUPPORTED):
        return {"topic": topic, "status": "out_of_scope", "matches": [], "withheld": []}
    sources = {s["source_id"]: s for s in corpus["sources"]}
    eligible = [p for p in corpus["passages"] if not gated or topic in p["topics"]]
    stale = [p for p in eligible if not source_current(sources[p["source_id"]], as_of, corpus["max_source_age_days"])]
    disputed = [p for p in eligible if p["review_state"] != "source_checked"]
    if disputed and gated:
        return {"topic": topic, "status":"source_review_required", "matches": [],
                "withheld": [p["passage_id"] for p in disputed]}
    excluded = {p["passage_id"] for p in stale+disputed}
    allowed = {p["passage_id"] for p in eligible}-excluded
    hits = rank(index, QUERIES[topic], allowed, k)
    status = ("partial_stale" if stale else "retrieved") if hits else ("stale_sources" if stale else "no_evidence")
    return {"topic": topic, "status": status,
            "matches": [{"passage_id": pid, "bm25_score": score} for pid, score in hits],
            "withheld": sorted(excluded)}


def verified_context(context, draft, review):
    rebuilt = confirm_case(draft, review)
    # Type-preserving equality, unlike Python's bool/int equivalence.
    if digest(context) != digest(rebuilt):
        raise ValueError("Clinical context differs from Phase 4.3 reviewed input.")
    return rebuilt


def evidence_card(passage, source):
    return {"citation_id": passage["passage_id"], "heading": passage["heading"],
            "source_id": source["source_id"], "title": source["title"],
            "publisher": source["publisher"], "url": source["url"], "section": passage["section"],
            "published_or_updated": source["published_or_updated"], "retrieved_on": source["retrieved_on"],
            "jurisdiction": source["jurisdiction"], "population": source["population"],
            "content_type": source["content_type"], "passage_sha256": digest(passage),
            "support_type": "source_checked_paraphrase_not_verbatim",
            "summary": passage["paraphrase"]}


def run_assessment(context, draft, review, corpus, index, k=3, as_of=None):
    if type(k) is not int or not 1 <= k <= 5:
        raise ValueError("k must be 1–5.")
    if digest(corpus) != CORPUS_SHA256:
        raise ValueError("Unapproved corpus.")
    verify_index(corpus, index)
    c = verified_context(context, draft, review)
    as_of = as_of or date.today()
    retrieval = c["retrieval_context"]
    terms, rejected = set(), set()
    for item in retrieval["symptom_terms"]:
        t = item["concept"]
        if item["site"] not in SITES.get(t, set()):
            rejected.add(t)
        else:
            terms.add(t)
    terms.update(retrieval["history_topics"])
    # A topic with any incompatible site is conservatively excluded for review.
    terms -= rejected
    results = [retrieve_topic(corpus,index,t,k,as_of) for t in sorted(terms)]
    results += [{"topic":t,"status":"incompatible_site","matches":[],"withheld":[]} for t in sorted(rejected)]
    passages = {p["passage_id"]:p for p in corpus["passages"]}
    sources = {s["source_id"]:s for s in corpus["sources"]}
    cards = [evidence_card(passages[pid],sources[passages[pid]["source_id"]]) for pid in sorted(
        {h["passage_id"] for r in results for h in r["matches"]})]
    withheld_refs = [{"topic":r["topic"],"reason":r["status"],"citation_id":pid,
                      "title":sources[passages[pid]["source_id"]]["title"],
                      "url":sources[passages[pid]["source_id"]]["url"],"section":passages[pid]["section"]}
                     for r in results for pid in r["withheld"]]
    pending = {"unresolved_notes":len(c["unresolved_candidates"]),
               "discarded_notes":len(c["discarded_candidate_ids"]),
               "unmapped_present_symptoms":sum(r["symptom"]["presence"]=="present" and r["symptom"]["concept"]=="other" for r in c["symptoms"]),
               "unmapped_present_history":sum(h["status"]=="present" and h["topic"]=="unspecified" for h in c["history"]),
               "symptom_conflicts":len(c["conflicts"]), "history_conflicts":len(c["history_conflicts"]),
               "unknown_or_not_assessed_symptoms":sum(r["symptom"]["presence"] in ("unknown","not_assessed") for r in c["symptoms"]),
               "unknown_or_not_assessed_history":sum(h["status"] in ("unknown","not_assessed") for h in c["history"]),
               "missing_fields":c["missing_fields"]}
    incomplete = any(pending.values()) or any(r["status"] != "retrieved" for r in results)
    status = ("partial_evidence" if incomplete else "evidence_retrieved") if cards else "evidence_unavailable"
    # Deterministic generation copies only source-checked evidence, never extends its claims.
    sections = [{"topic":r["topic"],"status":r["status"],"statements":[
        {"text":passages[h["passage_id"]]["paraphrase"],"citation_ids":[h["passage_id"]]}
        for h in r["matches"]]} for r in results]
    return {"schema_version":SCHEMA,"status":status,"data_mode":"synthetic","input_draft_sha256":c["draft_id"],
            "modality":c["modality"],"image_case_relation":c["image_case_relation"],
            "corpus_version":corpus["corpus_version"],"corpus_sha256":digest(corpus),
            "index_sha256":digest(index),"algorithm":ALGORITHM,"evaluated_on":as_of.isoformat(),"top_k_per_topic":k,
            "topic_results":results,"evidence_cards":cards,"withheld_source_references":withheld_refs,
            "grounded_report":{"method":"deterministic_citation_bound_assembly","sections":sections},
            "context_review_flags":pending,
            "warning":"Research only. General educational evidence, not a patient-specific diagnosis, risk estimate, test order or treatment recommendation. No image or classifier score was used or altered.",
            "limitations":["Only verified Phase 4.3 synthetic context; review identity is not verified.",
            "Small NCI-only US educational corpus; not professional practice guidelines or a clinical protocol.",
            "Scores are lexical relevance, not medical confidence. No automatic contradiction detection in prose; source-review flags must be curated.",
            "Snapshot-age policy is not live verification; currentness and applicability require professional review.",
            "Unknown, absent, conflicted and unresolved information is not treated as a confirmed retrieval topic.",
            "No model-generated medical claims; MedGemma image analysis remains separate."]}
