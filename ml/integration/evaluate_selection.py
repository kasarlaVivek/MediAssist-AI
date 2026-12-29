"""Compare frozen development cases and a separate synthetic challenge set."""
from collections import Counter
from pathlib import Path
from ml.clinical.service import prepare_case
from ml.rag.core import digest, read_json
from .evaluate import BENCH, summarize_rows
from .selection import propose_selection, validate_selection
from .text_refinement import SUCCESS

CHALLENGE = Path(__file__).resolve().parents[2]/"examples/phase5_2/challenge_benchmark.json"

def evaluate_set(adapter, path):
    fixture = read_json(path)
    rows = []
    for x in fixture["cases"]:
        draft = prepare_case({"data_mode":"synthetic","case_id":x["id"],
            "modality":"clinical_context_only","image_case_relation":"no_image",
            "symptom_notes":[{"text":x["note"],"source":"clinician_entered"}]})
        b = propose_selection(adapter, draft)
        records = validate_selection(draft, b)
        r = records[0] if records else {}
        pred = [s["text"] for s in r.get("spans",[])]
        status = r.get("status","not_targeted")
        rows.append({"case_id":x["id"],"expected_spans":x["expected_spans"],
                     "predicted_spans":pred,"status":status,
                     "exact_match":status in SUCCESS and set(pred)==set(x["expected_spans"]),
                     "enumeration_status":r.get("enumeration_status"),
                     "candidate_decisions":r.get("candidate_decisions",[]),
                     "note_decision":r.get("note_decision"),"model":b["model"]})
    metrics = summarize_rows(rows)
    del metrics["retried_cases"], metrics["retry_recovered_outputs"]
    decisions = [d for r in rows for d in r["candidate_decisions"] + ([r["note_decision"]] if r["note_decision"] else [])]
    metrics["candidate_decision_calls"] = sum(len(r["candidate_decisions"]) for r in rows)
    metrics["note_decision_calls"] = sum(r["note_decision"] is not None for r in rows)
    metrics["decision_counts"] = dict(Counter(d["decision"] for d in decisions))
    metrics["model_requests_returned"] = sum(d["attempt"]["model_returned"] for d in decisions)
    metrics["generation_seconds_total_reported"] = round(sum(d["attempt"]["generation_seconds"] or 0 for d in decisions),3)
    metrics["generation_calls_with_timing"] = sum(d["attempt"]["generation_seconds"] is not None for d in decisions)
    expected_count = metrics["expected_span_count"]
    enumerated = sum(len(set(r["expected_spans"]) & {d["span"]["text"] for d in r["candidate_decisions"]}) for r in rows)
    metrics["enumeration_recall"] = enumerated/expected_count if expected_count else None
    p,rec = metrics["micro_precision"],metrics["micro_recall"]
    metrics["micro_f1"] = 2*p*rec/(p+rec) if p is not None and rec is not None and p+rec else (0.0 if p is not None and rec is not None else None)
    return {"benchmark_sha256":digest(fixture),**metrics,
            "synthetic_exact_match_gate_passed":metrics["exact_match_count"] == metrics["cases"] and metrics["cases"]>0,
            "rows":rows}

def evaluate_benchmarks(adapter):
    original, challenge = evaluate_set(adapter,BENCH), evaluate_set(adapter,CHALLENGE)
    return {"schema_version":"phase5.2-llm-eval-v3",
            "original_benchmark":original,"challenge_benchmark":challenge,
            "synthetic_exact_match_gate_passed":all(x["synthetic_exact_match_gate_passed"] for x in (original,challenge)),
            "limitations":["Developer-authored synthetic tests, not clinical NLP validation.",
                           "Only enumerated literal spans can be selected; unknown grammar remains unresolved.",
                           "Partial or failed output never counts as exact match; recall counts omitted spans.",
                           "Generation timing is summed across reported calls; not total wall-clock time.",
                           "No patient-specific diagnostic interpretation or automatic review."]}
