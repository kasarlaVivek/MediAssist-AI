"""Review-first contract tests; offline only, no model/GPU inference."""
import copy
import unittest
from ml.integration.context_selection import propose_context
from ml.integration.review_first import create_review_bundle,validate_review_bundle,queue_view
from ml.integration.replay_review import replay_evaluation
from ml.integration.symptoms import expand,validate_proposals,reviewed_provenance
from ml.integration.evaluate_context import evaluate_benchmarks
from ml.integration.pipeline import clinical_analysis
from ml.rag.core import digest
from ml.tests.test_integration import demo,draft_for,META
from ml.tests.test_phase53 import Fake

def demo_bundle():
    d,prior=demo()
    source=propose_context(Fake(["A","B","B","B"]),d)
    return d,prior,source,create_review_bundle(d,source)

class Phase54Tests(unittest.TestCase):
    def test_preserves_source_and_both_spans(self):
        d,_,source,b=demo_bundle()
        self.assertEqual(source,b["source_proposal"])
        self.assertEqual(source["records"][0]["spans"][0]["text"],"Breast pain")
        self.assertEqual(len(source["records"][0]["spans"]),1)
        r=validate_proposals(d,b)[0]
        self.assertEqual([s["text"] for s in r["spans"]],["Breast pain","fatigue"])
        self.assertEqual([q["tier"] for q in r["review_queue"]],["higher_agreement","pending_model_review"])
        self.assertEqual(r["review_queue"][1]["source_decision"],"uncertain")

    def test_provenance_and_template(self):
        d,prior,source,b=demo_bundle()
        expanded,review,p=expand(d,b,prior)
        self.assertFalse(review["reviewed_context"])
        self.assertEqual([x["action"] for x in review["decisions"][-2:]],["unresolved","unresolved"])
        self.assertEqual(p["source_proposal_sha256"],source["proposal_sha256"])
        self.assertEqual([x["review_tier"] for x in p["proposal_links"]],["higher_agreement","pending_model_review"])
        q=queue_view(d,b,p)
        self.assertEqual(q["notes"][0]["original_note"]["text"],"Breast pain and fatigue")
        self.assertEqual([x["review_candidate_id"] for x in q["notes"][0]["items"]],["note-005","note-006"])
        self.assertEqual(q["notes"][0]["items"][1]["default_review_action"],"unresolved")

    def test_explicit_review_required_and_unresolved_not_retrieved(self):
        d,prior,_,b=demo_bundle()
        expanded,review,_=expand(d,b,prior)
        self.assertEqual(clinical_analysis(expanded,review,d,b)["clinical"]["status"],"review_rejected")
        review["reviewed_context"]=True
        r=clinical_analysis(expanded,review,d,b)
        self.assertNotIn("fatigue",[s["symptom"]["concept"] for s in r["clinical"]["context"]["symptoms"]])
        self.assertNotIn("fatigue",[s["concept"] for s in r["clinical"]["context"]["retrieval_context"]["symptom_terms"]])
        self.assertEqual(r["llm"]["linked_review_action_counts"],{"unresolved":2})
        review["decisions"][-1]["action"]="accept"
        r=clinical_analysis(expanded,review,d,b)
        self.assertIn("fatigue",[s["symptom"]["concept"] for s in r["clinical"]["context"]["symptoms"]])
        self.assertIn("fatigue",[s["concept"] for s in r["clinical"]["context"]["retrieval_context"]["symptom_terms"]])
        self.assertIn(r["rag"]["status"],("partial_evidence","evidence_retrieved"))
        self.assertEqual(r["llm"]["linked_review_action_counts"],{"unresolved":1,"accept":1})

    def record(self,note,adapter=None):
        d=draft_for([note]);s=propose_context(adapter or Fake(),d)
        b=create_review_bundle(d,s)
        return validate_review_bundle(d,b)[0]

    def test_other_person_withheld(self):
        r=self.record("Mother has breast pain; patient reports fatigue.")
        self.assertEqual([s["text"] for s in r["spans"]],["fatigue"])
        self.assertEqual(r["review_queue"][0]["tier"],"context_withheld")

    def test_shared_negation_remains_original_note_review(self):
        r=self.record("No fever or fatigue.")
        self.assertEqual([s["text"] for s in r["spans"]],["No fever"])
        self.assertEqual(r["review_queue"][1]["tier"],"manual_context_review")
        self.assertFalse(r["review_queue"][1]["eligible_for_review_draft"])

    def test_unsupported_no_symptom_invented(self):
        r=self.record("Patient reports dizziness.")
        self.assertEqual(r["spans"],[])
        self.assertEqual(r["status"],"manual_context_review")
        self.assertIsNotNone(r["note_decision"])

    def test_failed_generation_not_promoted(self):
        r=self.record("Breast pain and fatigue",Fake(["X","B","A","B"]))
        self.assertEqual([s["text"] for s in r["spans"]],["fatigue"])
        self.assertEqual(r["review_queue"][0]["tier"],"manual_context_review")

    def test_model_excluded_stays_inspectable(self):
        r=self.record("Breast pain and fatigue",Fake(["B","A","B","A"]))
        self.assertEqual(r["spans"],[])
        self.assertTrue(all(x["tier"]=="model_excluded" for x in r["review_queue"]))

    def test_limit_does_not_drop_candidates_silently(self):
        r=self.record("Breast pain; fever; fatigue; nipple discharge; breast swelling.")
        self.assertEqual(r["spans"],[])
        self.assertEqual(len(r["review_queue"]),5)
        self.assertTrue(all(x["queue_reason"]=="review_candidate_limit_or_overlap" for x in r["review_queue"]))

    def test_rehashed_queue_tamper_rejected(self):
        d,_,_,b=demo_bundle()
        q=copy.deepcopy(b);q["records"][0]["review_queue"][1]["tier"]="higher_agreement"
        q["proposal_sha256"]=digest({k:v for k,v in q.items() if k!="proposal_sha256"})
        with self.assertRaises(ValueError): validate_proposals(d,q)

    def test_rehashed_source_tamper_rejected(self):
        d,_,_,b=demo_bundle()
        q=copy.deepcopy(b);q["source_proposal"]["records"][0]["candidate_decisions"][1]["span"]["start"]=9
        source=q["source_proposal"];source["proposal_sha256"]=digest({k:v for k,v in source.items() if k!="proposal_sha256"})
        q["source_proposal_sha256"]=source["proposal_sha256"]
        q["proposal_sha256"]=digest({k:v for k,v in q.items() if k!="proposal_sha256"})
        with self.assertRaises(ValueError): validate_proposals(d,q)

    def test_rejects_old_review_binding(self):
        d,prior,_,b=demo_bundle()
        expanded,_,_=expand(d,b,prior)
        with self.assertRaises(ValueError): reviewed_provenance(d,b,expanded,prior)

    def test_replay_and_separate_safety_cases(self):
        e=evaluate_benchmarks(Fake())
        r=replay_evaluation(e,META)
        self.assertTrue(r["synthetic_review_queue_gate_passed"])
        self.assertEqual(r["new_gpu_calls"],0)
        self.assertEqual(r["combined_extraction_benchmarks"]["expected_span_count"],24)
        self.assertEqual(r["combined_extraction_benchmarks"]["review_queue_true_positive_spans"],24)
        self.assertEqual(r["safety_benchmark"]["passed_cases"],5)
        self.assertEqual(r["combined_extraction_benchmarks"]["negative_cases_resolved_without_queue"],8)

    def test_replay_rejects_tampered_summary(self):
        e=evaluate_benchmarks(Fake());e["original_benchmark"]["micro_recall"]=0.3
        with self.assertRaises(ValueError):replay_evaluation(e,META)

    def test_replay_rejects_tampered_candidate_and_safety(self):
        e=evaluate_benchmarks(Fake())
        q=copy.deepcopy(e);q["original_benchmark"]["rows"][0]["candidate_decisions"][0]["span"]["start"]=9
        with self.assertRaises(ValueError):replay_evaluation(q,META)
        q=copy.deepcopy(e);q["safety_benchmark"]["rows"][0]["required_unresolved"]=[]
        with self.assertRaises(ValueError):replay_evaluation(q,META)
