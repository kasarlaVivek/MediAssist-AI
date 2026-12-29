"""Prepare and explicitly review synthetic clinical context, independent of images."""
import hashlib
import json
from .schemas import CaseInput, ReviewDecisions
from .extract import extract_note

SCHEMA_VERSION = "phase4.3-v1"
WARNING = ("Synthetic research case only. No clinical diagnosis, triage, treatment or test recommendation. "
           "Clinical context does not alter image classifier scores. Review is simulated, not verified clinician identity.")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def prepare_case(value):
    case = CaseInput.model_validate(value)
    rows = []
    for i, symptom in enumerate(case.symptoms, 1):
        rows.append({"candidate_id": f"structured-{i:03d}", "origin": "structured",
                     "candidate": symptom.model_dump(mode="json"), "status": "pending_review",
                     "reason": None})
    for i, note in enumerate(case.symptom_notes, 1):
        candidate, reason = extract_note(note)
        rows.append({"candidate_id": f"note-{i:03d}", "origin": "note",
                     "source_note": note.model_dump(mode="json"),
                     "candidate": candidate.model_dump(mode="json") if candidate else None,
                     "status": "pending_review", "reason": reason})
    draft = {"schema_version": SCHEMA_VERSION, "case": case.model_dump(mode="json"),
             "candidates": rows, "status": "pending_review", "warning": WARNING}
    return {**draft, "draft_id": _digest(draft)}


def _conflicts(records):
    """Flag overlapping current present/absent reports; no silent resolution."""
    conflicts = []
    for i, a in enumerate(records):
        x = a["symptom"]
        for b in records[i+1:]:
            y = b["symptom"]
            if x["concept"] != y["concept"] or x["other_label"] != y["other_label"]:
                continue
            if {x["presence"], y["presence"]} != {"present", "absent"}:
                continue
            if x["site"] != y["site"] and "unknown" not in (x["site"], y["site"]):
                continue
            if x["laterality"] != y["laterality"] and not (
                {"unknown", "bilateral"} & {x["laterality"], y["laterality"]}):
                continue
            conflicts.append({"concept": x["concept"], "candidate_ids": [a["candidate_id"], b["candidate_id"]],
                              "reason": "overlapping_present_absent_reports"})
    return conflicts


def confirm_case(draft, value):
    if not isinstance(draft, dict) or "case" not in draft:
        raise ValueError("Invalid draft.")
    # Recompute to prevent stale or altered candidate data.
    expected = prepare_case(draft["case"])
    if draft != expected:
        raise ValueError("Draft differs from reproducible prepared input; prepare again.")
    if not isinstance(value, dict) or value.get("reviewed_context") is not True:
        raise ValueError("Explicit simulated context review is required.")
    review = ReviewDecisions.model_validate(value)
    if review.draft_id != draft["draft_id"]:
        raise ValueError("Review is for a different draft.")
    items = {r["candidate_id"]: r for r in draft["candidates"]}
    decisions = {d.candidate_id: d for d in review.decisions}
    if len(decisions) != len(review.decisions) or set(decisions) != set(items):
        raise ValueError("Review must address each candidate exactly once.")
    confirmed, unresolved, discarded = [], [], []
    for cid, item in items.items():
        d = decisions[cid]
        if d.action == "accept" and item["candidate"] is None:
            raise ValueError("An unparsed note must be manually replaced, marked unresolved or discarded.")
        if d.action in ("accept", "replace"):
            symptom = d.replacement.model_dump(mode="json") if d.action == "replace" else item["candidate"]
            confirmed.append({"candidate_id": cid, "origin": item["origin"], "action": d.action,
                              "symptom": symptom})
        elif d.action == "unresolved":
            unresolved.append({"candidate_id": cid, "reason": item["reason"] or "reviewer_marked_unresolved"})
        else:
            discarded.append(cid)
    conflicts = _conflicts(confirmed)
    blocked = {cid for c in conflicts for cid in c["candidate_ids"]}
    # Only non-conflicting, explicitly present, approved vocabulary enters retrieval.
    # Never copy note text, identifiers or free-text history to a retrieval query.
    retrieval = sorted({(r["symptom"]["concept"], r["symptom"]["site"])
                        for r in confirmed if r["candidate_id"] not in blocked
                        and r["symptom"]["presence"] == "present"
                        and r["symptom"]["concept"] != "other"})
    case = draft["case"]
    history_statuses = {}
    for h in case["history"]:
        if h["topic"] != "unspecified":
            history_statuses.setdefault(h["topic"], set()).add(h["status"])
    history_conflicts = sorted(t for t, statuses in history_statuses.items()
                               if {"present", "absent"} <= statuses)
    history_terms = sorted(t for t, statuses in history_statuses.items()
                           if statuses == {"present"})
    return {
        "schema_version": SCHEMA_VERSION, "case_id": case["case_id"], "data_mode": case["data_mode"],
        "reviewer_mode": review.reviewer_mode, "draft_id": draft["draft_id"],
        "status": "reviewed_with_unresolved" if unresolved or conflicts or history_conflicts else "reviewed",
        "modality": case["modality"], "image_case_relation": case["image_case_relation"],
        "age": case["age"], "presenting_concern": case["presenting_concern"],
        "history": case["history"], "symptoms": confirmed,
        "unresolved_candidates": unresolved, "discarded_candidate_ids": discarded,
        "conflicts": conflicts, "history_conflicts": history_conflicts,
        "missing_fields": [k for k in ("age", "presenting_concern") if case[k] is None]
                          + (["history"] if not case["history"] else [])
                          + (["symptoms"] if not confirmed else []),
        "retrieval_context": {"status": "ready" if retrieval or history_terms else "no_confirmed_present_terms",
                              "symptom_terms": [{"concept": c, "site": s} for c, s in retrieval],
                              "history_topics": history_terms},
        "warning": WARNING,
        "limitations": ["Extraction covers a small exact-clause vocabulary, not general clinical NLP.",
                        "History is reviewed as entered, not independently verified or interpreted.",
                        "Retrieval context excludes raw notes, unconfirmed, absent, unknown and conflicting symptoms.",
                        "No image analysis, disease prediction, urgency score or clinical recommendation is produced."],
    }
