"""Offline contract tests; scripted labels are not MedGemma measurements."""
import copy
import unittest
from ml.integration.selection import propose_selection, validate_selection, ALLOWED, CAP
from ml.integration.symptoms import expand, validate_proposals, reviewed_provenance
from ml.integration.evaluate_selection import evaluate_set, CHALLENGE
from ml.integration.evaluate import BENCH
from ml.rag.core import digest
from ml.tests.test_phase51 import Scripted
from ml.tests.test_integration import demo, draft_for

def scripted(*labels):
    return Scripted([(x+"\nEND","end_marker") for x in labels])

class Phase52Tests(unittest.TestCase):
    def test_independent_inclusion_and_review(self):
        draft, prior = demo()
        adapter = scripted("INCLUDE","INCLUDE")
        b = propose_selection(adapter,draft)
        r = validate_proposals(draft,b)[0]
        self.assertEqual(r["status"],"pending_review")
        self.assertEqual([s["text"] for s in r["spans"]],["Breast pain","fatigue"])
        self.assertEqual(adapter.calls,[(CAP,ALLOWED),(CAP,ALLOWED)])
        expanded,review,p = expand(draft,b,prior)
        self.assertFalse(review["reviewed_context"])
        self.assertEqual([x["action"] for x in review["decisions"][-2:]],["unresolved","unresolved"])
        self.assertEqual(len(p["note_statuses"][0]["candidate_decisions"]),2)
        review["reviewed_context"]=True
        self.assertEqual(reviewed_provenance(draft,b,expanded,review)["status"],"reviewed_suggestions")

    def test_partial_uncertainty(self):
        d,_ = demo()
        b = propose_selection(scripted("INCLUDE","UNCERTAIN"),d)
        r = validate_selection(d,b)[0]
        self.assertEqual(r["status"],"partial_review")
        self.assertEqual([s["text"] for s in r["spans"]],["Breast pain"])

    def test_other_person(self):
        d = draft_for(["Mother reports breast pain; subject reports fatigue."])
        r = validate_selection(d,propose_selection(scripted("EXCLUDE","INCLUDE"),d))[0]
        self.assertEqual([s["text"] for s in r["spans"]],["fatigue"])

    def test_negative_choices(self):
        d = draft_for(["Mother reports breast pain."])
        r = validate_selection(d,propose_selection(scripted("EXCLUDE"),d))[0]
        self.assertEqual(r["status"],"model_abstained")

    def test_no_candidates(self):
        d = draft_for(["No clinical observations supplied."])
        for label,status in [("EXCLUDE","model_abstained"),("INCLUDE","no_supported_candidate"),("UNCERTAIN","selection_uncertain")]:
            r = validate_selection(d,propose_selection(scripted(label),d))[0]
            self.assertEqual(r["status"],status)
            self.assertEqual(r["spans"],[])
            self.assertEqual(r["candidate_decisions"],[])

    def test_invalid_and_truncated_not_abstentions(self):
        d,_ = demo()
        b = propose_selection(Scripted([("INCLUDE","token_limit"),("unexpected","end_marker")]),d)
        r = validate_selection(d,b)[0]
        self.assertEqual(r["status"],"selection_failed")
        self.assertEqual(r["spans"],[])
        self.assertNotIn("unexpected",str(b))

    def test_tampering_rejected_even_with_rehashed_bundle(self):
        d,_ = demo()
        b = propose_selection(scripted("INCLUDE","INCLUDE"),d)
        for mutation in ("span","decision","attempt"):
            q=copy.deepcopy(b)
            decision=q["records"][0]["candidate_decisions"][0]
            if mutation=="span": decision["span"]["start"]=1
            if mutation=="decision": decision["decision"]="exclude"
            if mutation=="attempt": decision["attempt"]["max_new_tokens"]=99
            q["proposal_sha256"]=digest({k:v for k,v in q.items() if k!="proposal_sha256"})
            with self.assertRaises(ValueError): validate_selection(d,q)

    def test_frozen_benchmark_contract(self):
        x=evaluate_set(scripted(*(["INCLUDE"]*8),"EXCLUDE","EXCLUDE"),BENCH)
        self.assertEqual(x["exact_match_count"],6)
        self.assertEqual(x["enumeration_recall"],1)
        self.assertEqual(x["micro_recall"],1)
        self.assertTrue(x["synthetic_exact_match_gate_passed"])

    def test_challenge_contract(self):
        labels=["INCLUDE","INCLUDE","INCLUDE","INCLUDE","EXCLUDE","INCLUDE",
                "INCLUDE","INCLUDE","INCLUDE","INCLUDE","EXCLUDE","EXCLUDE","EXCLUDE"]
        x=evaluate_set(scripted(*labels),CHALLENGE)
        self.assertEqual(x["exact_match_count"],8)
        self.assertEqual(x["enumeration_recall"],1)
        self.assertTrue(x["synthetic_exact_match_gate_passed"])

    def test_uncertainty_is_not_successful_negative(self):
        x=evaluate_set(scripted(*(["INCLUDE"]*8),"UNCERTAIN","EXCLUDE"),BENCH)
        self.assertEqual(x["exact_match_count"],5)
        self.assertEqual(x["successful_negative_abstentions"],1)
        self.assertFalse(x["synthetic_exact_match_gate_passed"])
