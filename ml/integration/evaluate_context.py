"""Phase 5.3 benchmarks: separate context filtering from model abstention,
and test unresolved safety cases without counting ambiguity as a true negative."""
from collections import Counter
from pathlib import Path
from ml.clinical.service import prepare_case
from ml.rag.core import digest,read_json
from .evaluate import BENCH
from .evaluate_selection import CHALLENGE
from .context_selection import propose_context,validate_context

CONTEXT_BENCH=Path(__file__).resolve().parents[2]/"examples/phase5_3/context_benchmark.json"
SUCCESS={"pending_review","model_abstained","context_abstained"}

def _row(adapter,x):
    draft=prepare_case({"data_mode":"synthetic","case_id":x["id"],
        "modality":"clinical_context_only","image_case_relation":"no_image",
        "symptom_notes":[{"text":x["note"],"source":"clinician_entered"}]})
    b=propose_context(adapter,draft)
    records=validate_context(draft,b)
    r=records[0] if records else {}
    pred=[s["text"] for s in r.get("spans",[])]
    return {"case_id":x["id"],"expected_spans":x["expected_spans"],"predicted_spans":pred,
            "status":r.get("status","not_targeted"),"model":b["model"],
            "candidate_decisions":r.get("candidate_decisions",[]),"note_decision":r.get("note_decision"),
            "enumeration_status":r.get("enumeration_status")}

def _items(r):
    return r["candidate_decisions"]+([r["note_decision"]] if r["note_decision"] else [])

def _calls(rows):
    ds=[d for r in rows for d in _items(r)]
    vs=[v for d in ds for v in d["votes"]]
    return {"decision_items":len(ds),"model_calls":len(vs),
            "model_requests_returned":sum(v["attempt"]["model_returned"] for v in vs),
            "completed_model_calls":sum(v["attempt"]["status"]=="completed" for v in vs),
            "model_vote_counts":dict(Counter(v["decision"] for v in vs)),
            "model_consensus_counts":dict(Counter(d["model_consensus"] for d in ds)),
            "final_decision_counts":dict(Counter(d["decision"] for d in ds)),
            "resolution_counts":dict(Counter(d["resolution"] for d in ds)),
            "context_withheld_model_include_count":sum(d["resolution"]=="context_withheld" and d["model_consensus"]=="include" for d in ds),
            "generation_seconds_total_reported":round(sum(v["attempt"]["generation_seconds"] or 0 for v in vs),3),
            "generation_calls_with_timing":sum(v["attempt"]["generation_seconds"] is not None for v in vs)}

def _metrics(rows):
    tp=fp=fn=enumerated=0
    raw_tp=raw_fp=0
    for r in rows:
        a,e=set(r["predicted_spans"]),set(r["expected_spans"])
        tp+=len(a&e);fp+=len(a-e);fn+=len(e-a)
        d=r["candidate_decisions"]
        enumerated+=len(e&{v["span"]["text"] for v in d})
        raw={v["span"]["text"] for v in d if v["model_consensus"]=="include"}
        raw_tp+=len(raw&e);raw_fp+=len(raw-e)
        r["exact_match"]=r["status"] in SUCCESS and a==e
    n=len(rows)
    neg=[r for r in rows if not r["expected_spans"]]
    completed=sum(r["status"] in SUCCESS for r in rows)
    exact=sum(r["exact_match"] for r in rows)
    model_abst=sum(r["status"]=="model_abstained" and not r["predicted_spans"] for r in neg)
    rule_abst=sum(r["status"]=="context_abstained" and not r["predicted_spans"] for r in neg)
    calls=_calls(rows)
    return {"cases":n,"completed_outputs":completed,"unresolved_or_failed_outputs":n-completed,
            "completion_rate":completed/n if n else None,"exact_match_count":exact,
            "exact_match_all_cases":exact/n if n else None,
            "expected_span_count":tp+fn,"true_positive_spans":tp,"false_positive_spans":fp,"false_negative_spans":fn,
            "micro_precision":tp/(tp+fp) if tp+fp else None,"micro_recall":tp/(tp+fn) if tp+fn else None,
            "micro_f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "enumeration_recall":enumerated/(tp+fn) if tp+fn else None,
            "pre_context_model_consensus_true_positive_spans":raw_tp,
            "pre_context_model_consensus_false_positive_spans":raw_fp,
            "negative_cases":len(neg),"successful_model_negative_abstentions":model_abst,
            "successful_context_negative_abstentions":rule_abst,
            "successful_negative_resolutions":model_abst+rule_abst,
            "negative_resolution_rate":(model_abst+rule_abst)/len(neg) if neg else None,
            "negative_false_proposal_cases":sum(bool(r["predicted_spans"]) for r in neg),
            "status_counts":dict(Counter(r["status"] for r in rows)),**calls,
            "synthetic_exact_match_gate_passed":bool(n and exact==n and calls["model_calls"]>0
                    and calls["completed_model_calls"]==calls["model_calls"])}

def evaluate_set(adapter,path):
    fixture=read_json(path)
    rows=[_row(adapter,x) for x in fixture["cases"]]
    return {"benchmark_sha256":digest(fixture),**_metrics(rows),"rows":rows}

def evaluate_safety(adapter):
    fixture=read_json(CONTEXT_BENCH)
    rows=[]
    for x in fixture["safety_cases"]:
        r=_row(adapter,x)
        unresolved=[d["span"]["text"] for d in r["candidate_decisions"] if d["decision"]=="uncertain"]
        ok=(r["status"]==x["expected_status"]
            and set(r["predicted_spans"])==set(x["expected_spans"])
            and set(unresolved)==set(x["required_unresolved"]))
        rows.append({**r,"expected_status":x["expected_status"],"required_unresolved":x["required_unresolved"],
                     "unresolved_spans":unresolved,"safety_expectation_met":ok})
    calls=_calls(rows)
    return {"benchmark_sha256":digest(fixture),"cases":len(rows),
            "passed_cases":sum(r["safety_expectation_met"] for r in rows),**calls,
            "safety_gate_passed":bool(rows and all(r["safety_expectation_met"] for r in rows)
               and calls["model_calls"]>0 and calls["completed_model_calls"]==calls["model_calls"]),"rows":rows}

def evaluate_benchmarks(adapter):
    original,challenge,context=[evaluate_set(adapter,p) for p in (BENCH,CHALLENGE,CONTEXT_BENCH)]
    safety=evaluate_safety(adapter)
    gate=all(r["synthetic_exact_match_gate_passed"] for r in (original,challenge,context))
    return {"schema_version":"phase5.3-context-eval-v4","original_benchmark":original,
            "challenge_benchmark":challenge,"context_benchmark":context,"safety_benchmark":safety,
            "synthetic_exact_match_gate_passed":gate,"synthetic_development_gate_passed":gate and safety["safety_gate_passed"],
            "limitations":["Small developer-authored synthetic benchmarks, not clinical accuracy.",
                "Context guard abstentions are distinct from model abstentions; no unsupported symptoms inferred absent.",
                "Paired categorical votes are not calibrated scores or probabilities.",
                "Unresolved safety cases are tested separately and are not counted as true negatives.",
                "Rules are narrow and can miss or misinterpret real clinical context. Explicit full-note review is required."]}
