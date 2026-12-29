import unittest
import numpy as np
from PIL import Image
from ml.brain_mri.vlm import observe,render_slice

class Fake:
    def __init__(self, responses): self.responses=iter(responses)
    def generate(self,*args,**kw):
        response=next(self.responses)
        if isinstance(response,Exception): raise response
        return response,{"token_limit_reached":False}

class Phase82Tests(unittest.TestCase):
    def test_agreement(self):
        self.assertEqual(observe(Fake(["A","B"]),Image.new("RGB",(32,32)),"outline")["proposal"],"outline_visible")
    def test_same_letter_disagrees(self):
        self.assertEqual(observe(Fake(["A","A"]),None,"outline")["status"],"unresolved")
    def test_unknown(self):
        self.assertEqual(observe(Fake(["U","U"]),None,"outline")["status"],"model_abstained")
    def test_no_free_text_or_failure(self):
        for raw in ("A because tumor", "A B", RuntimeError()):
            self.assertEqual(observe(Fake([raw,"B"]),None,"outline")["status"],"unresolved")
    def test_render_grayscale_geometry(self):
        x=np.arange(24*32*16*4,dtype=np.float32).reshape(24,32,16,4)
        image,window=render_slice(x,6,0)
        self.assertEqual(image.size,(24,32))
        a=np.asarray(image)
        self.assertTrue(np.array_equal(a[:,:,0],a[:,:,2]))
        self.assertLess(window[0],window[1])
    def test_report_binding_and_review(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from ml.brain_mri.vlm import run,review_summary
        from ml.brain_mri.data import read_json,write_json
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"observations"
            x=np.arange(24*32*16*4,dtype=np.float32).reshape(24,32,16,4)
            with patch("ml.brain_mri.vlm.verify_source",return_value=(x,8,{"subject_id":"fixture"})):
                report=run(None,None,None,None,None,out,Fake(["A","B"]*4))
            self.assertEqual(report["summary"]["pending_review"],4)
            review=read_json(out/"review_template.json")
            for d in review["decisions"]: d["decision"]="accept"
            write_json(out/"review.json",review)
            result=review_summary(out,out/"review.json",out/"summary.json")
            self.assertEqual(result["counts"]["accept"],4)
            self.assertFalse(result["clinical_validation"])
            (out/report["records"][0]["image"]).write_bytes(b"modified")
            with self.assertRaises(ValueError):
                review_summary(out,out/"review.json",out/"summary2.json")
