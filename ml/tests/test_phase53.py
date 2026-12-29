"""Software contract tests; scripted output is not actual model performance."""
import copy
import unittest
from ml.integration.context_selection import propose_context,validate_context,MAPS,ALLOWED
from ml.integration.evaluate_context import evaluate_benchmarks,evaluate_set,BENCH,CHALLENGE
from ml.integration.symptoms import expand,validate_proposals,reviewed_provenance
from ml.rag.core import digest
from ml.tests.test_integration import demo,draft_for,META

class Fake:
    def __init__(self,labels=None):
        self.labels=iter(labels) if labels is not None else None
        self.calls=[]
    def generate_text_refined(self,prompt,*,max_new_tokens,allowed_responses=None):
        i=len(self.calls)%2
        self.calls.append(prompt)
        # Adversarial baseline: always semantic INCLUDE, even for other people.
        label=next(self.labels) if self.labels is not None else ("A" if i==0 else "B")
        return label+"\nEND",{**META,"termination_reason":"end_marker","generated_tokens":3,
                              "generation_seconds":0.1,"peak_allocated_mib":0.0}

class Phase53Tests(unittest.TestCase):
    def record(self,note,adapter=None):
        d=draft_for([note]);b=propose_context(adapter or Fake(),d)
        return validate_context(d,b)[0]

    def test_demo_inclusion_and_review(self):
        d,prior=demo();a=Fake();b=propose_context(a,d)
        r=validate_proposals(d,b)[0]
        self.assertEqual([s["text"] for s in r["spans"]],["Breast pain","fatigue"])
        self.assertEqual(len(a.calls),4)
        expanded,review,p=expand(d,b,prior)
        self.assertFalse(review["reviewed_context"])
        self.assertEqual([x["action"] for x in review["decisions"][-2:]],["unresolved","unresolved"])
        self.assertEqual(len(p["note_statuses"][0]["candidate_decisions"][0]["votes"]),2)
        review["reviewed_context"]=True
        self.assertEqual(reviewed_provenance(d,b,expanded,review)["status"],"reviewed_suggestions")

    def test_same_letter_disagreement(self):
        r=self.record("Breast pain and fatigue",Fake(["A","A","A","A"]))
        self.assertEqual(r["status"],"selection_uncertain")
        self.assertEqual(r["spans"],[])

    def test_other_person_context_blocks_overinclusion(self):
        r=self.record("Mother reports breast pain; subject reports fatigue.")
        self.assertEqual([s["text"] for s in r["spans"]],["fatigue"])
        d=r["candidate_decisions"][0]
        self.assertEqual((d["model_consensus"],d["resolution"]),("include","context_withheld"))

    def test_relative_is_reporter(self):
        r=self.record("Mother reports patient has left breast pain; father has fatigue.")
        self.assertEqual([s["text"] for s in r["spans"]],["left breast pain"])

    def test_explicit_scope_switch(self):
        r=self.record("Sister has breast swelling and subject reports fatigue.")
        self.assertEqual([s["text"] for s in r["spans"]],["fatigue"])

    def test_instruction_scope(self):
        r=self.record("Instructions: record breast lump; patient reports moderate breast pain for 2 days.")
        self.assertEqual([s["text"] for s in r["spans"]],["moderate breast pain for 2 days"])

    def test_comma_subject_switch(self):
        r=self.record("Mother has fatigue, patient reports breast pain.")
        self.assertEqual([s["text"] for s in r["spans"]],["breast pain"])

    def test_family_history_not_current_patient_symptom(self):
        r=self.record("Family history of breast pain; patient reports fatigue.")
        self.assertEqual([s["text"] for s in r["spans"]],["fatigue"])

    def test_reviewed_clinical_branch(self):
        from ml.integration.pipeline import clinical_analysis
        d,prior=demo();b=propose_context(Fake(),d)
        expanded,review,_=expand(d,b,prior)
        self.assertEqual(clinical_analysis(expanded,review,d,b)["clinical"]["status"],"review_rejected")
        review["reviewed_context"]=True
        for decision in review["decisions"][-2:]:
            decision["action"]="accept"
        r=clinical_analysis(expanded,review,d,b)
        self.assertEqual(r["llm"]["status"],"reviewed_suggestions")
        self.assertIn("fatigue",[s["symptom"]["concept"] for s in r["clinical"]["context"]["symptoms"]])
        self.assertIn(r["rag"]["status"],("partial_evidence","evidence_retrieved"))

    def test_no_documentation_not_model_abstention(self):
        r=self.record("No clinical observations supplied.")
        self.assertEqual(r["status"],"context_abstained")
        self.assertEqual(r["note_decision"]["model_consensus"],"include")

    def test_unsupported_not_negative(self):
        r=self.record("Patient reports dizziness.",Fake(["B","A"]))
        self.assertEqual(r["status"],"no_supported_candidate")
        self.assertEqual(r["spans"],[])

    def test_shared_negation(self):
        r=self.record("No fever or fatigue.")
        self.assertEqual(r["status"],"partial_review")
        self.assertEqual([s["text"] for s in r["spans"]],["No fever"])
        self.assertEqual(r["candidate_decisions"][1]["decision"],"uncertain")

    def test_explicit_model_exclusion(self):
        r=self.record("Breast pain and fatigue",Fake(["B","A","B","A"]))
        self.assertEqual(r["status"],"model_abstained")

    def test_invalid_votes_do_not_imply_negative(self):
        r=self.record("Breast pain and fatigue",Fake(["X","B","A","B"]))
        self.assertEqual(r["status"],"partial_review")
        self.assertEqual([s["text"] for s in r["spans"]],["fatigue"])

    def test_tamper_rejected(self):
        d,_=demo();b=propose_context(Fake(),d)
        for key,value in [("context",{}),("model_consensus","exclude"),("votes",[]),("decision","exclude")]:
            q=copy.deepcopy(b);q["records"][0]["candidate_decisions"][0][key]=value
            q["proposal_sha256"]=digest({k:v for k,v in q.items() if k!="proposal_sha256"})
            with self.assertRaises(ValueError):validate_proposals(d,q)

    def test_adversarial_all_include_replay(self):
        e=evaluate_benchmarks(Fake())
        self.assertTrue(e["synthetic_development_gate_passed"])
        self.assertEqual(e["original_benchmark"]["pre_context_model_consensus_false_positive_spans"],1)
        self.assertEqual(e["challenge_benchmark"]["pre_context_model_consensus_false_positive_spans"],3)
        for k in ("original_benchmark","challenge_benchmark","context_benchmark"):
            self.assertEqual(e[k]["micro_recall"],1)
            self.assertEqual(e[k]["false_positive_spans"],0)
            self.assertEqual(e[k]["successful_model_negative_abstentions"],0)
        self.assertEqual(e["safety_benchmark"]["passed_cases"],5)

    def test_failed_model_calls_fail_gate_even_with_context_withhold(self):
        e=evaluate_set(Fake(["A","B"]*8+["X","B","A","B"]),BENCH)
        self.assertEqual(e["exact_match_count"],6)
        self.assertFalse(e["synthetic_exact_match_gate_passed"])
