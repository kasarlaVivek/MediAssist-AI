"""Revalidate and replay Phase 5.3 benchmark JSON without GPU or new inference."""
import copy
from collections import Counter
from ml.clinical.service import prepare_case
from ml.rag.core import digest,read_json
from .context_selection import SCHEMA as SOURCE_SCHEMA, WARNING as SOURCE_WARNING
from .evaluate_context import BENCH,CHALLENGE,CONTEXT_BENCH,_metrics,_calls
from .review_first import create_review_bundle

SCHEMA="phase5.4-review-queue-eval-v5"

def _equal(got,expected,label):
    if got!=expected:
        raise ValueError("Phase 5.3 evaluation mismatch: "+label)

def _reconstruct(row,x,expected_model):
    _equal(row["case_id"],x["id"],"case id")
    _equal(row["expected_spans"],x["expected_spans"],"expected spans")
    _equal(row["model"],expected_model,"model metadata")
    d=prepare_case({"data_mode":"synthetic","case_id":x["id"],
        "modality":"clinical_context_only","image_case_relation":"no_image",
        "symptom_notes":[{"text":x["note"],"source":"clinician_entered"}]})
    # Source evaluation stores predicted text rather than the complete proposal.
    # Rebuild from the exact candidate dictionaries then replay Phase 5.3 validator.
    spans=[s["span"] for s in row["candidate_decisions"] if s["span"]["text"] in row["predicted_spans"]]
    _equal([s["text"] for s in spans],row["predicted_spans"],"predicted span binding")
    source={"schema_version":SOURCE_SCHEMA,"data_mode":"synthetic","original_draft_sha256":d["draft_id"],
            "model":row["model"],"records":[{"note_id":"note-001","status":row["status"],"spans":spans,
                "enumeration_status":row["enumeration_status"],"candidate_decisions":row["candidate_decisions"],
                "note_decision":row["note_decision"]}],"skipped_note_ids":[],"warning":SOURCE_WARNING}
    source["proposal_sha256"]=digest(source)
    return create_review_bundle(d,source)["records"][0]

def _row(row,x,expected_model):
    record=_reconstruct(row,x,expected_model)
    q=record["review_queue"]
    higher=[s["span"]["text"] for s in q if s["eligible_for_review_draft"] and s["tier"]=="higher_agreement"]
    pending=[s["span"]["text"] for s in q if s["eligible_for_review_draft"] and s["tier"]=="pending_model_review"]
    eligible=[s["text"] for s in record["spans"]]
    return {"case_id":row["case_id"],"expected_spans":x["expected_spans"],
            "phase53_status":row["status"],"phase53_proposed_spans":row["predicted_spans"],
            "higher_agreement_spans":higher,"pending_model_review_spans":pending,
            "review_queue_spans":eligible,"queue_status":record["status"],
            "manual_context_review_spans":[s["span"]["text"] for s in q if s["tier"]=="manual_context_review"],
            "withheld_spans":[s["span"]["text"] for s in q if s["tier"]=="context_withheld"],
            "model_excluded_spans":[s["span"]["text"] for s in q if s["tier"]=="model_excluded"],
            "note_decision":record["note_decision"],"review_queue":q}

def _summary(rows):
    tp=fp=fn=0
    for r in rows:
        e,a=set(r["expected_spans"]),set(r["review_queue_spans"])
        tp+=len(e&a);fp+=len(a-e);fn+=len(e-a)
    neg=[r for r in rows if not r["expected_spans"]]
    negative_clear=[r for r in neg if not r["review_queue_spans"] and r["phase53_status"] in {"context_abstained","model_abstained"}]
    exact=sum(set(r["review_queue_spans"])==set(r["expected_spans"])
              and (bool(r["expected_spans"]) or r in negative_clear) for r in rows)
    return {"cases":len(rows),"expected_span_count":tp+fn,"review_queue_true_positive_spans":tp,
            "review_queue_false_positive_spans":fp,"review_queue_missing_expected_spans":fn,
            "review_queue_precision":tp/(tp+fp) if tp+fp else None,
            "review_queue_recall":tp/(tp+fn) if tp+fn else None,
            "review_queue_f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "review_queue_exact_match_count":exact,
            "higher_agreement_span_count":sum(len(r["higher_agreement_spans"]) for r in rows),
            "pending_model_review_span_count":sum(len(r["pending_model_review_spans"]) for r in rows),
            "negative_cases":len(neg),"negative_cases_resolved_without_queue":len(negative_clear),
            "tier_counts":dict(Counter(s["tier"] for r in rows for s in r["review_queue"]))}

def replay_evaluation(evaluation,expected_model):
    _equal(evaluation["schema_version"],"phase5.3-context-eval-v4","schema")
    combined=[]
    result={}
    for name,path in (("original_benchmark",BENCH),("challenge_benchmark",CHALLENGE),("context_benchmark",CONTEXT_BENCH)):
        fixture=read_json(path);source=evaluation[name]
        _equal(source["benchmark_sha256"],digest(fixture),"benchmark fingerprint")
        _equal(len(source["rows"]),len(fixture["cases"]),"row count")
        copied=copy.deepcopy(source["rows"])
        metrics=_metrics(copied)
        for k,v in metrics.items(): _equal(source[k],v,name+" "+k)
        for before,after in zip(source["rows"],copied): _equal(before["exact_match"],after["exact_match"],"source exact match")
        rows=[_row(r,x,expected_model) for r,x in zip(source["rows"],fixture["cases"])]
        summary=_summary(rows)
        gate=(summary["review_queue_exact_match_count"]==summary["cases"] and
              metrics["model_calls"]>0 and metrics["completed_model_calls"]==metrics["model_calls"])
        result[name]={"benchmark_sha256":digest(fixture),"phase53_metrics":metrics,
                      **summary,"review_queue_gate_passed":gate,"rows":rows}
        combined.extend(rows)
    source=evaluation["safety_benchmark"];fixture=read_json(CONTEXT_BENCH)
    _equal(source["benchmark_sha256"],digest(fixture),"safety fingerprint")
    _equal(len(source["rows"]),len(fixture["safety_cases"]),"safety row count")
    safety=[]
    source_passed=[]
    for r,x in zip(source["rows"],fixture["safety_cases"]):
        item=_row(r,x,expected_model)
        unresolved=[s["span"]["text"] for s in r["candidate_decisions"] if s["decision"]=="uncertain"]
        _equal(r["expected_status"],x["expected_status"],"expected safety status")
        _equal(r["required_unresolved"],x["required_unresolved"],"required unresolved")
        _equal(r["unresolved_spans"],unresolved,"unresolved span binding")
        original_ok=(r["status"]==x["expected_status"] and set(r["predicted_spans"])==set(x["expected_spans"])
                      and set(unresolved)==set(x["required_unresolved"]))
        _equal(r["safety_expectation_met"],original_ok,"source safety expectation")
        source_passed.append(original_ok)
        ok=(original_ok and set(item["review_queue_spans"])==set(x["expected_spans"])
            and set(item["manual_context_review_spans"])>=set(x["required_unresolved"])
            and not (set(item["review_queue_spans"])&set(x["required_unresolved"])))
        safety.append({**item,"required_unresolved":x["required_unresolved"],"review_queue_safety_expectation_met":ok})
    calls=_calls(source["rows"])
    for k,v in calls.items(): _equal(source[k],v,"safety "+k)
    _equal(source["cases"],len(safety),"safety cases")
    _equal(source["passed_cases"],sum(source_passed),"safety pass count")
    source_safety_gate=bool(safety and all(source_passed) and calls["model_calls"]>0 and calls["completed_model_calls"]==calls["model_calls"])
    _equal(source["safety_gate_passed"],source_safety_gate,"source safety gate")
    source_exact_gate=all(result[k]["phase53_metrics"]["synthetic_exact_match_gate_passed"] for k in result)
    _equal(evaluation["synthetic_exact_match_gate_passed"],source_exact_gate,"source exact gate")
    _equal(evaluation["synthetic_development_gate_passed"],source_exact_gate and source_safety_gate,"source development gate")
    safety_gate=bool(source_safety_gate and all(r["review_queue_safety_expectation_met"] for r in safety))
    gate=all(v["review_queue_gate_passed"] for v in result.values()) and safety_gate
    return {"schema_version":SCHEMA,"status":"offline_replay_completed","source_evaluation_sha256":digest(evaluation),
            "source_evaluation_schema":evaluation["schema_version"],"source_phase53_development_gate_passed":evaluation["synthetic_development_gate_passed"],
            "new_gpu_calls":0,**result,"combined_extraction_benchmarks":_summary(combined),
            "safety_benchmark":{"benchmark_sha256":digest(fixture),"cases":len(safety),"passed_cases":sum(r["review_queue_safety_expectation_met"] for r in safety),
                                "source_phase53_safety_gate_passed":source_safety_gate,"review_queue_safety_gate_passed":safety_gate,"rows":safety},
            "synthetic_review_queue_gate_passed":gate,"clinical_review_required":True,
            "limitations":["Validated structure and recomputed metrics, not authentication of GPU artifact origin.",
                "Replay uses previously seen developer-authored synthetic cases; not independent or clinical evaluation.",
                "Queue precision/recall measures only candidates available for review, not model extraction accuracy or approved symptoms.",
                "Manual-context items, unsupported notes and exclusions remain inspectable in the original note; no diagnosis.",
                "No new GPU calls or model changes; source Phase 5.3 decisions remain unchanged."]}
