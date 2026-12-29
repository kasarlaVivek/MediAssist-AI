"""Summarize output-contract results, not medical accuracy."""
from collections import Counter

# User-reported original Phase 4 results, reviewed on 2026-12-22.
BASELINE = {
    "sample_01_description.json": "answered",
    "sample_01_vqa.json": "invalid_or_unsupported_output",
    "sample_02_description.json": "invalid_or_unsupported_output",
    "sample_02_vqa.json": "answered",
}
BASELINE_MODEL_REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"


def summarize(results):
    """Results is a mapping of unique filename to actual analyze() response."""
    statuses = Counter()
    reasons = Counter()
    recovery = 0
    first_valid = 0
    totals = []
    for result in results.values():
        status = result["status"]
        statuses[status] += 1
        attempts = result["attempts"]
        if not attempts:
            continue
        first_valid += attempts[0]["validation"] == "accepted"
        recovery += len(attempts) == 2 and attempts[-1]["validation"] == "accepted"
        for attempt in attempts:
            if attempt["validation"] != "accepted":
                reasons[attempt["validation"]] += 1
        if result["total_generation_seconds"] is not None:
            totals.append(result["total_generation_seconds"])
    n = sum(statuses.values()) - statuses["unsupported_question"]
    valid = statuses["answered"] + statuses["insufficient_evidence"]
    return {
        "model_requests": n, "answered": statuses["answered"],
        "valid_abstentions": statuses["insufficient_evidence"],
        "rejected": statuses["invalid_or_unsupported_output"],
        "policy_rejections": statuses["unsupported_question"],
        "first_attempt_valid": first_valid, "recovered_by_retry": recovery,
        "valid_output_rate": valid/n if n else None,
        "answered_rate": statuses["answered"]/n if n else None,
        "rejection_reasons_all_attempts": dict(reasons),
        "mean_total_generation_seconds": round(sum(totals)/len(totals), 3) if totals else None,
        "note": "Contract acceptance and answer rate, not image factuality or clinical accuracy.",
    }


def compare_original(results):
    if set(results) != set(BASELINE):
        raise ValueError("Baseline comparison requires exactly the four original requests.")
    same_revision = all(r.get("model", {}).get("revision") == BASELINE_MODEL_REVISION
                        for r in results.values())
    return {
        "baseline_source": "User-provided original Phase 4 output files (2 of 4 answered).",
        "same_model_revision": same_revision,
        "original_answered_rate": 0.5, "original_valid_output_rate": 0.5,
        "phase4_1_answered_rate": 0.0, "phase4_1_valid_output_rate": 0.0,
        "phase4_1_mean_total_generation_seconds": 51.312,
        "original_mean_generation_seconds": 10.14125,
        "refined": summarize(results),
        "cases": [{"file": filename, "original": status,
                   "phase4_1": "invalid_or_unsupported_output",
                   "refined": results[filename]["status"],
                   "attempts": results[filename]["attempt_count"]}
                  for filename, status in BASELINE.items()],
        "limitations": ["Same sample filenames/questions assumed; original image hashes unavailable.",
                        "Two samples used for prompt development; not independent evaluation.",
                        "Hardware and runtime differences may affect generation.",
                        "No clinical or factual correctness claim."],
    }
