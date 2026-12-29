"""CPU-only review queue derived from validated Phase 5.3 artifacts.

No new model calls. A queue item is not a confirmed symptom.
"""
import copy
from ml.rag.core import digest
from .context_selection import validate_context, SCHEMA as SOURCE_SCHEMA
from .symptoms import MAX_SPANS

SCHEMA="phase5.4-review-first-v5"
WARNING=("Synthetic review queue only. All linked symptom candidates require explicit simulated review; "
         "model agreement is not confidence or clinical validation. Context-ambiguous, unsupported "
         "and withheld items require inspection of the original note; no symptom absence is inferred.")

def _queue_record(record):
    queue=[]
    for d in record["candidate_decisions"]:
        action=d["context"]["action"]
        decision=d["decision"]
        if action=="withhold":
            tier="context_withheld"
        elif action=="review" or decision=="failed":
            tier="manual_context_review"
        elif decision=="include":
            tier="higher_agreement"
        elif decision=="uncertain" and d["resolution"]=="model_disagreement_or_uncertainty":
            tier="pending_model_review"
        else:
            tier="model_excluded"
        queue.append({"source_candidate_id":d["candidate_id"],"span":copy.deepcopy(d["span"]),
                      "tier":tier,"source_decision":decision,"source_resolution":d["resolution"],
                      "context":copy.deepcopy(d["context"]),"model_consensus":d["model_consensus"],
                      "eligible_for_review_draft":tier in {"higher_agreement","pending_model_review"}})
    eligible=[q for q in queue if q["eligible_for_review_draft"]]
    spans=[q["span"] for q in eligible]
    # Preserve Phase 5.3 bound and never append overlapping isolated candidates.
    if len(spans)>MAX_SPANS or any(a["end"]>b["start"] for a,b in zip(spans,spans[1:])):
        for q in eligible:
            q["eligible_for_review_draft"]=False
            q["tier"]="manual_context_review"
            q["queue_reason"]="review_candidate_limit_or_overlap"
        spans=[]
        status="manual_context_review"
    elif spans:
        status="review_queue_ready"
    elif record["status"] in {"context_abstained","model_abstained"}:
        status="no_linked_candidates"
    else:
        status="manual_context_review"
    return {**copy.deepcopy(record),"status":status,"source_record_status":record["status"],
            "source_selected_spans":copy.deepcopy(record["spans"]),"spans":spans,"review_queue":queue}

def create_review_bundle(draft,source):
    if not isinstance(source,dict) or source.get("schema_version")!=SOURCE_SCHEMA:
        raise ValueError("Phase 5.4 requires an original Phase 5.3 proposal bundle.")
    records=validate_context(draft,source)
    payload={"schema_version":SCHEMA,"data_mode":"synthetic","original_draft_sha256":draft["draft_id"],
             "source_proposal_sha256":source["proposal_sha256"],"source_proposal":copy.deepcopy(source),
             "model":copy.deepcopy(source["model"]),"records":[_queue_record(r) for r in records],
             "skipped_note_ids":copy.deepcopy(source["skipped_note_ids"]),"warning":WARNING}
    return {**payload,"proposal_sha256":digest(payload)}

def validate_review_bundle(draft,bundle):
    if not isinstance(bundle,dict) or bundle.get("schema_version")!=SCHEMA:
        raise ValueError("Invalid review-first bundle.")
    expected=create_review_bundle(draft,bundle.get("source_proposal"))
    if bundle!=expected:
        raise ValueError("Review queue differs from reproducible Phase 5.3 source.")
    return expected["records"]

def queue_view(draft,bundle,provenance):
    records=validate_review_bundle(draft,bundle)
    original={r["candidate_id"]:r for r in draft["candidates"]}
    links={(x["original_note_id"],x["source_candidate_id"]):x["candidate_id"] for x in provenance["proposal_links"]}
    notes=[]
    for r in records:
        items=[]
        for q in r["review_queue"]:
            link=links.get((r["note_id"],q["source_candidate_id"]))
            items.append({**q,"review_candidate_id":link,"default_review_action":"unresolved" if link else None})
        notes.append({"original_note_id":r["note_id"],"original_note":original[r["note_id"]]["source_note"],
                      "source_record_status":r["source_record_status"],"queue_status":r["status"],
                      "items":items,"note_decision":r["note_decision"],"source_votes":r["candidate_decisions"]})
    return {"schema_version":SCHEMA,"proposal_sha256":bundle["proposal_sha256"],
            "source_proposal_sha256":bundle["source_proposal_sha256"],
            "expanded_draft_sha256":provenance["expanded_draft_sha256"],"status":"pending_simulated_review",
            "notes":notes,"skipped_note_ids":bundle["skipped_note_ids"],"warning":WARNING}
