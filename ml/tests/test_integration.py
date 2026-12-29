import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from ml.clinical.service import prepare_case,confirm_case
from ml.rag.core import digest,read_json
from ml.vlm.adapter import read_config
from ml.integration.symptoms import parse_spans,propose,expand,reviewed_provenance,validate_proposals
from ml.integration.pipeline import run_pipeline,assemble,clinical_analysis,import_vlm,MODALITY,sha_file
from ml.integration.evaluate import evaluate_llm

ROOT=Path(__file__).resolve().parents[2]
EX=ROOT/"examples/phase4_3"
CFG=read_config()
META={"model_id":CFG["model_id"],"revision":CFG["revision"],"quantization":"nf4","gpu":"TEST_DOUBLE"}
class FakeLLM:
    """Explicit unit-test double only; never used by production CLI or notebook."""
    def __init__(self,value): self.value=value;self.calls=0
    def generate_text_refined(self,prompt,*,max_new_tokens,allowed_responses=None):
        self.calls+=1
        return self.value+"\nEND",{**META,"termination_reason":"end_marker","generated_tokens":12}

def demo():
    d=prepare_case(read_json(EX/"synthetic_case.json"));r=read_json(EX/"synthetic_review.json")
    return d,r

def draft_for(notes):
    return prepare_case({"case_id":"SYN-TEST","data_mode":"synthetic","modality":"clinical_context_only",
                         "image_case_relation":"no_image","symptom_notes":[{"text":n} for n in notes]})

def fake_vlm(image_sha,size=(300,256),observations=None,status="answered"):
    value={"schema_version":"phase5-vlm-v1","image_sha256":image_sha,
           "result":{"task":"describe","modality_declared":MODALITY,"image_size":list(size),
                     "prompt_version":"phase4.2","output_format":"python_structured_plain_text",
                     "status":status,"observations":observations if observations is not None else ["Pink and purple patterns are visible."],"model":META}}
    return {**value,"bundle_sha256":digest(value)}

class Phase5Tests(unittest.TestCase):
    def test_literal_spans(self):
        note={"text":"No fever; left moderate breast pain for 3 weeks worsening.","source":"clinician_entered"}
        spans,status=parse_spans("SPAN: No fever\nSPAN: left moderate breast pain for 3 weeks worsening",note)
        self.assertEqual(status,"pending_review")
        self.assertEqual(spans[0]["candidate"]["presence"],"absent")
        self.assertEqual(spans[1]["candidate"]["duration"]["value"],3)
        self.assertEqual(spans[1]["candidate"]["laterality"],"left")

    def test_span_invalid(self):
        n={"text":"Breast pain and fatigue","source":"unknown"}
        for raw in ("Diagnosis cancer","SPAN: severe breast pain","SPAN: pain","SPAN: Breast pain\nSPAN: Breast pain",
                    "SPAN: Breast pain\nrecommend tests","SPAN: Breast pain\nSPAN: fever"):
            with self.subTest(raw=raw):
                self.assertEqual(parse_spans(raw,n)[0],[])
        self.assertEqual(parse_spans("SPAN: Breast pain",n,True)[1],"token_limit")
        self.assertEqual(parse_spans("NONE",n)[1],"model_abstained")

    def test_propose_expand_review(self):
        d,r=demo();fake=FakeLLM("SPAN: Breast pain\nSPAN: fatigue")
        b=propose(fake,d); self.assertEqual(fake.calls,1)
        new,template,p=expand(d,b,r)
        self.assertFalse(template["reviewed_context"])
        self.assertEqual([x["candidate_id"] for x in p["proposal_links"]],["note-005","note-006"])
        self.assertEqual([x["action"] for x in template["decisions"][-2:]],["unresolved","unresolved"])
        with self.assertRaises(ValueError):confirm_case(new,template)
        template["reviewed_context"]=True
        for x in template["decisions"][-2:]:x["action"]="accept"
        rp=reviewed_provenance(d,b,new,template)
        self.assertEqual(rp["status"],"reviewed_suggestions")
        result=clinical_analysis(new,template,d,b)
        self.assertEqual(result["clinical"]["status"],"reviewed_with_unresolved")
        self.assertIn("fatigue",[x["topic"] for x in result["rag"]["topic_results"]])
        self.assertEqual(next(x for x in result["rag"]["topic_results"] if x["topic"]=="fatigue")["status"],"out_of_scope")

    def test_tampered_data(self):
        d,r=demo();b=propose(FakeLLM("SPAN: Breast pain"),d)
        fake=copy.deepcopy(b);fake["records"][0]["spans"][0]["candidate"]["presence"]="absent"
        fake["proposal_sha256"]=digest({k:v for k,v in fake.items() if k!="proposal_sha256"})
        with self.assertRaises(ValueError):validate_proposals(d,fake)
        with self.assertRaises(ValueError):validate_proposals(draft_for(["Breast pain and fever"]),b)
        new,template,_=expand(d,b,r)
        template["reviewed_context"]=True
        with self.assertRaises(ValueError):reviewed_provenance(d,b,d,r)
        self.assertEqual(clinical_analysis(d,r,d,b)["clinical"]["status"],"review_rejected")

    def test_wrong_model_and_abstention(self):
        class Wrong(FakeLLM):
            def generate_text_refined(self,prompt,*,max_new_tokens,allowed_responses=None):return "SPAN: Breast pain",{"model_id":"other","revision":"unknown"}
        d,_=demo()
        self.assertEqual(propose(Wrong(""),d)["records"][0]["status"],"generation_unavailable")
        self.assertEqual(propose(FakeLLM("NONE"),d)["records"][0]["spans"],[])

    def test_no_prompt_for_structured_note(self):
        fake=FakeLLM("NONE")
        b=propose(fake,draft_for(["No fever"]))
        self.assertEqual(fake.calls,0)
        self.assertEqual(b["records"],[])

    def test_only_reviewed_terms(self):
        d,r=demo();b=propose(FakeLLM("SPAN: fatigue"),d)
        new,template,_=expand(d,b,r)
        template["reviewed_context"]=True
        result=clinical_analysis(new,template,d,b)
        self.assertNotIn("fatigue",[t["concept"] for t in result["clinical"]["context"]["retrieval_context"]["symptom_terms"]])

    def test_vlm_hash_and_gate(self):
        sha="a"*64;b=fake_vlm(sha)
        self.assertEqual(import_vlm(b,sha,(300,256))["status"],"answered")
        with self.assertRaises(ValueError):import_vlm(b,"b"*64,(300,256))
        with self.assertRaises(ValueError):import_vlm(fake_vlm(sha,observations=["This is cancer."]),sha,(300,256))
        self.assertEqual(import_vlm(fake_vlm(sha,status="insufficient_evidence",observations=[]),sha,(300,256))["observations"],[])

    def test_clinical_only(self):
        d,r=demo()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"out";result=run_pipeline(p,"SYN-DEMO-001",draft=d,review=r)
            self.assertEqual(result["status"],"clinical_only_review")
            self.assertEqual(result["medical_evidence"]["status"],"partial_evidence")
            self.assertEqual(result["image_analysis"]["classifier"]["status"],"not_run")
            with self.assertRaises(FileExistsError):run_pipeline(p,"SYN-DEMO-001",draft=d,review=r)

    def test_case_id_mismatch_and_missing_review(self):
        d,r=demo()
        with tempfile.TemporaryDirectory() as t:
            res=run_pipeline(Path(t)/"a","SYN-DIFFERENT",draft=d,review=r)
            self.assertEqual(res["clinical_analysis"]["status"],"case_id_mismatch")
            res=run_pipeline(Path(t)/"b","SYN-DEMO-001",draft=d)
            self.assertEqual(res["clinical_analysis"]["status"],"review_required")

    def test_benign_concerns_preserved_independent(self):
        d,r=demo()
        image={"input":{"status":"validated_declared_modality"},"gradcam":{"status":"available"},"vlm":{"status":"answered"},
               "classifier":{"status":"available","experimental_prediction":"benign","model_scores":{"benign":.9,"malignant":.1}}}
        res=assemble(image,clinical_analysis(d,r),MODALITY,"SYN-DEMO-001")
        no_c=assemble(image,clinical_analysis(),MODALITY,"SYN-DEMO-001")
        self.assertEqual(res["image_analysis"]["classifier"],no_c["image_analysis"]["classifier"])
        self.assertEqual(res["pairing_status"],"unlinked_or_unverified")
        self.assertIn("benign_patch_prediction_does_not_resolve_documented_clinical_concerns",res["review"]["flags"])
        self.assertEqual(res["review"]["clinical_concerns"][0]["concept"],"breast_pain")
        self.assertIsNone(res["review"]["final_clinical_interpretation"])

    def test_image_failure_preserves_clinical(self):
        d,r=demo()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);img=p/"bad.png";img.write_bytes(b"bad")
            res=run_pipeline(p/"out","SYN-DEMO-001",image=img,draft=d,review=r)
            self.assertEqual(res["status"],"clinical_only_review")
            self.assertEqual(res["image_analysis"]["input"]["status"],"rejected")

    def test_actual_cpu_architecture_smoke(self):
        # Random checkpoint and artificial RGB noise are synthetic plumbing fixtures only.
        import torch,numpy as np
        from PIL import Image
        from ml.classification.model import build_model
        from ml.classification.common import DATA_CONFIG
        from ml.classification.infer import predict
        d,r=demo()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);img=p/"fixture.png";cp=p/"fixture.pt"
            Image.fromarray(np.random.default_rng(8).integers(0,256,(256,300,3),dtype=np.uint8)).save(img)
            cfg=json.loads(DATA_CONFIG.read_text())
            torch.set_num_threads(4);torch.manual_seed(4)
            model=build_model(False)
            torch.save({"schema_version":1,"architecture":"efficientnet_b0","class_to_index":{"benign":0,"malignant":1},
                        "model_state_dict":model.state_dict(),"preprocessing":cfg,"epoch":0},cp)
            output=run_pipeline(p/"one","SYN-DEMO-001",image=img,checkpoint=cp,draft=d,review=r,vlm_bundle=fake_vlm(sha_file(img)))
            out2=run_pipeline(p/"two","SYN-DEMO-001",image=img,checkpoint=cp)
            cl=output["image_analysis"]["classifier"]
            self.assertEqual(cl["status"],"available")
            self.assertEqual(cl,out2["image_analysis"]["classifier"])
            old=predict(img,cp)
            self.assertEqual(old["model_scores"],cl["model_scores"])
            self.assertTrue((p/"one/gradcam/comparison.png").is_file())
            self.assertIn(output["image_analysis"]["gradcam"]["status"],["available","no_positive_or_spatially_varying_signal"])
            self.assertEqual(output["image_analysis"]["vlm"]["status"],"answered")
            # Same bytes with wrong modality cannot run image branches.
            wrong=run_pipeline(p/"three","SYN-DEMO-001",modality="brain_mri",image=img,checkpoint=cp,draft=d,review=r)
            self.assertEqual(wrong["image_analysis"]["input"]["status"],"rejected")
            self.assertEqual(wrong["medical_evidence"]["status"],"partial_evidence")

    def test_benchmark_test_double(self):
        e=evaluate_llm(FakeLLM("NONE"))
        self.assertEqual(e["cases"],6)
        self.assertEqual(e["micro_recall"],0)
        self.assertEqual(e["model_requests_returned"],6)
