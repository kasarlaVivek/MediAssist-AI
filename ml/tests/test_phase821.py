import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile

import numpy as np
from ml.brain_mri import vlm,vlm_refined as refined
from ml.brain_mri.data import read_json,write_json,sha_file
from ml.vlm.text_constraints import finite_choice_sequences,finished_choice,PrefixChoices

class Fake:
    def __init__(self,values): self.values=iter(values)
    def generate_image_choice(self,image,prompt,**kwargs):
        token=next(self.values)
        if isinstance(token,Exception): raise token
        return token,{"constrained":True,"termination_reason":"choice_eos","token_limit_reached":False}

class Tokenizer:
    def encode(self,text,add_special_tokens=False): return [ord(t) for t in text]
    def decode(self,seq,skip_special_tokens=True): return "".join(chr(t) for t in seq)

class Tests(unittest.TestCase):
    def test_token_grammar_and_eos(self):
        seq=finite_choice_sequences(Tokenizer(),("A","B","U"),4,{0})
        trie=PrefixChoices(list(seq),{0})
        self.assertEqual(trie.allowed([]),[65,66,85])
        self.assertEqual(trie.allowed([65]),[0])
        self.assertEqual(finished_choice([65,0],seq,{0}),"A")
        self.assertIsNone(finished_choice([65],seq,{0}))
        self.assertIsNone(finished_choice([65,66,0],seq,{0}))
        with self.assertRaises(ValueError): finite_choice_sequences(Tokenizer(),("A","B"),1,{0})
    def test_agreement_and_abstention(self):
        for values,expected in [(["A","B"],"pending_review"),(["B","A"],"pending_review"),
                                (["A","A"],"unresolved"),(["U","U"],"model_abstained"),
                                (["A","U"],"unresolved")]:
            self.assertEqual(refined.observe(Fake(values),None,"outline")["status"],expected)
    def test_retry_only_invalid(self):
        result=refined.observe(Fake([RuntimeError(),"A","B"]),None,"outline")
        self.assertEqual(result["status"],"pending_review")
        self.assertEqual(len(result["votes"][0]["attempts"]),2)
        self.assertEqual(result["votes"][0]["attempts"][0]["status"],"generation_failed")
        result=refined.observe(Fake(["A explanation",None,"B"]),None,"outline")
        self.assertEqual(result["status"],"unresolved")
        self.assertEqual(len(result["votes"][0]["attempts"]),2)
    def test_invalid_metadata_not_accepted(self):
        class Invalid:
            def generate_image_choice(self,*a,**k): return "A",{"constrained":False,"termination_reason":"choice_eos","token_limit_reached":False}
        self.assertEqual(refined.observe(Invalid(),None,"outline")["status"],"unresolved")
    def test_comparison_and_review_binding(self):
        x=np.arange(24*32*16*4,dtype=np.float32).reshape(24,32,16,4)
        provenance={"subject_id":"fixture"}
        class Baseline:
            def generate(self,*a,**k):return "INVALID",{"token_limit_reached":False}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch("ml.brain_mri.vlm.verify_source",return_value=(x,8,provenance)):
                baseline=vlm.run(None,None,None,None,None,root/"base",Baseline())
                report=refined.run(None,None,None,None,None,root/"new",root/"base"/"vlm_observations.json",Fake(["A","B"]*4))
            self.assertEqual(report["summary"]["valid_votes"],8)
            self.assertEqual(report["summary"]["pending_review"],4)
            self.assertEqual(report["baseline_comparison"]["baseline_valid_votes"],0)
            self.assertTrue(report["baseline_comparison"]["same_rendered_png_bytes"])
            self.assertFalse(report["clinical_validation"])
            review=read_json(root/"new"/"review_template.json")
            for d in review["decisions"]:d["decision"]="accept"
            write_json(root/"new"/"review.json",review)
            result=vlm.review_summary(root/"new",root/"new"/"review.json",root/"summary.json")
            self.assertEqual(result["counts"]["accept"],4)
            with self.assertRaises(ValueError): refined.compare_baseline(baseline,report["records"],{"subject_id":"different"})
