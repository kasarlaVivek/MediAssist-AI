"""Phase 5.1 metrics distinguish model return, completed output and failed abstention."""
from pathlib import Path
from collections import Counter
from ml.clinical.service import prepare_case
from ml.rag.core import read_json,digest
from .symptoms import propose
from .text_refinement import SUCCESS

BENCH=Path(__file__).resolve().parents[2]/"examples/phase5/llm_benchmark.json"

def summarize_rows(rows):
    tp=fp=fn=0
    for r in rows:
        a,e=set(r["predicted_spans"]),set(r["expected_spans"])
        tp+=len(a&e);fp+=len(a-e);fn+=len(e-a)
    n=len(rows)
    completed=[r for r in rows if r["status"] in SUCCESS]
    negative=[r for r in rows if not r["expected_spans"]]
    neg_ok=sum(r["status"]=="model_abstained" and not r["predicted_spans"] for r in negative)
    correct=sum(r["status"] in SUCCESS and set(r["predicted_spans"])==set(r["expected_spans"]) for r in rows)
    retries=sum(len(r.get("attempts",[]))>1 for r in rows)
    recovered=sum(len(r.get("attempts",[]))>1 and r["status"] in SUCCESS for r in rows)
    return {"cases":n,"model_requests_returned":sum(r.get("model") is not None for r in rows),
            "completed_outputs":len(completed),"failed_outputs":n-len(completed),
            "completion_rate":len(completed)/n if n else None,
            "exact_match_count":correct,"exact_match_all_cases":correct/n if n else None,
            "exact_match_completed_cases":correct/len(completed) if completed else None,
            "expected_span_count":tp+fn,"true_positive_spans":tp,"false_positive_spans":fp,
            "micro_precision":tp/(tp+fp) if tp+fp else None,"micro_recall":tp/(tp+fn) if tp+fn else None,
            "negative_cases":len(negative),"successful_negative_abstentions":neg_ok,
            "negative_abstention_rate":neg_ok/len(negative) if negative else None,
            "negative_failed_outputs":sum(r["status"] not in SUCCESS for r in negative),
            "negative_false_proposal_cases":sum(bool(r["predicted_spans"]) for r in negative),
            "retried_cases":retries,"retry_recovered_outputs":recovered,
            "status_counts":dict(Counter(r["status"] for r in rows))}

def evaluate_llm(adapter):
    fixture=read_json(BENCH)
    rows=[]
    for x in fixture["cases"]:
        d=prepare_case({"data_mode":"synthetic","case_id":x["id"],
                        "modality":"clinical_context_only","image_case_relation":"no_image",
                        "symptom_notes":[{"text":x["note"],"source":"clinician_entered"}]})
        b=propose(adapter,d)
        pred=[s["text"] for r in b["records"] for s in r["spans"]]
        record=b["records"][0] if b["records"] else {}
        status=record.get("status","not_targeted")
        rows.append({"case_id":x["id"],"expected_spans":x["expected_spans"],"predicted_spans":pred,
                     "status":status,"exact_match":status in SUCCESS and set(pred)==set(x["expected_spans"]),
                     "attempts":record.get("attempts",[]),"selection_unavailable_reason":record.get("selection_unavailable_reason"),"model":b["model"]})
    metrics=summarize_rows(rows)
    return {"schema_version":"phase5.1-llm-eval-v2",
            "status":"benchmark_completed" if metrics["completed_outputs"]==metrics["cases"] else "benchmark_completed_with_failures",
            "benchmark_sha256":digest(fixture),**metrics,
            "synthetic_exact_match_gate_passed":metrics["exact_match_count"]==metrics["cases"] and metrics["completed_outputs"]==metrics["cases"],
            "rows":rows,
            "limitations":["Synthetic developer-authored literal-span benchmark, not clinical NLP accuracy.",
                           "Exact match counts any failed output as incorrect, including negative cases.",
                           "Recall includes missing spans from rejected generations; precision is undefined if no proposals.",
                           "Constrained selection is bounded to enumerated literal candidates; NONE remains a model choice.",
                           "Contextual accuracy, negation scope and completeness need professional review."]}
