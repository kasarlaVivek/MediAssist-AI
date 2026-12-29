import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np
from ml.brain_mri import hybrid,vlm
from ml.brain_mri.vlm_refined import PROTOCOL,observe,summary
from ml.brain_mri.data import sha_file,write_json,read_json

def fixture(left,right):
    a=np.zeros((64,64),np.uint8)
    a[8:56,8:32]=left
    a[8:56,32:56]=right
    return Image.fromarray(a).convert("RGB")

class Fake:
    def __init__(self,values):self.values=iter(values)
    def generate_image_choice(self,*a,**k):
        return next(self.values),{"constrained":True,"termination_reason":"choice_eos","token_limit_reached":False}

class HybridTests(unittest.TestCase):
    def test_synthetic_symmetry(self):
        m=hybrid.measure(fixture(110,110))
        self.assertEqual(m["proxy"],"low_display_difference")
        self.assertEqual(m["mirrored_pixel_mae"],0)
        self.assertEqual(m["absolute_mean_delta"],0)
        self.assertEqual(m["outline_metrics"]["largest_component_fraction"],1)
    def test_synthetic_difference(self):
        m=hybrid.measure(fixture(60,200))
        self.assertEqual(m["proxy"],"strong_display_difference")
        self.assertEqual(m["mirrored_pixel_mae"],140)
        self.assertEqual(m["histogram_total_variation"],1)
        self.assertEqual(m["mirrored_large_difference_fraction"],1)
    def test_empty_or_one_sided_indeterminate(self):
        for a in (fixture(0,0),fixture(0,100)):
            self.assertEqual(hybrid.measure(a)["proxy"],"indeterminate")
    def test_odd_center_skipped_and_color_rejected(self):
        a=np.full((64,65,3),100,np.uint8)
        a[:,32]=255
        self.assertEqual(hybrid.measure(Image.fromarray(a))["proxy"],"low_display_difference")
        a[0,0,2]=0
        with self.assertRaises(ValueError):hybrid.measure(Image.fromarray(a))
    def test_conflict_does_not_replace_proposal(self):
        m=hybrid.measure(fixture(60,200))
        o=observe(Fake(["B","A"]),None,"brightness_pattern")
        audit=hybrid.adjudicate(o,m)
        self.assertEqual(audit["audit_status"],"proxy_conflict")
        self.assertEqual(audit["original_proposal"],"no_clear_visible_difference")
        self.assertIsNone(audit["verified_observation"])
        outline=observe(Fake(["A","B"]),None,"outline")
        self.assertEqual(hybrid.adjudicate(outline,m)["audit_status"],"manual_review_only")
        abstain=observe(Fake(["U","U"]),None,"brightness_pattern")
        self.assertEqual(hybrid.adjudicate(abstain,m)["audit_status"],"no_model_proposal")
    def test_source_hash_and_vote_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            inf={"schema_version":"phase8.1-inference-v1","declared_modality":"brain_mri","channels":hybrid.CHANNELS,
                "checkpoint_sha256":"checkpoint","manifest_sha256":"manifest","input_sha256":"input",
                "preview_axial_index":2,"canonical_shape":[64,64,4],"predicted_foreground_voxels":12}
            write_json(root/"result.json",inf)
            provenance={"image_sha256":"input","checkpoint_sha256":"checkpoint","manifest_sha256":"manifest",
                        "inference_sha256":sha_file(root/"result.json")}
            records=[]
            for seq in ("FLAIR","T2w"):
                name=f"axial_2_{seq}.png"
                image=fixture(60,200)
                image.save(root/name)
                records.append({"axial_index":2,"sequence":seq,"image":name,"image_sha256":sha_file(root/name),
                    "display_window":[0,255],"observations":[observe(Fake(["B","A"]),image,"brightness_pattern"),
                    observe(Fake(["A","B"]),image,"outline")]})
            report={"schema_version":PROTOCOL,"review_required":True,"clinical_validation":False,
                    "provenance":provenance,"records":records,"summary":summary(records)}
            write_json(root/"vlm.json",report)
            result=hybrid.run(root/"vlm.json",root,root/"result.json",root/"out")
            self.assertEqual(result["summary"]["proxy_conflict"],2)
            self.assertEqual(result["summary"]["manual_review_only"],2)
            self.assertEqual(result["summary"]["auto_accepted"],0)
            self.assertEqual(sha_file(root/"vlm.json"),sha_file(root/"out"/"source_vlm_observations.json"))
            review=read_json(root/"out"/"hybrid_review_template.json")
            for d in review["decisions"]:d["decision"]="uncertain"
            write_json(root/"out"/"review.json",review)
            rev=hybrid.review_summary(root/"out",root/"out"/"review.json",root/"review_summary.json")
            self.assertEqual(rev["counts"]["uncertain"],4)
            self.assertFalse(rev["clinical_validation"])
            report["records"][0]["observations"][0]["proposal"]="visible_difference"
            write_json(root/"vlm.json",report)
            with self.assertRaisesRegex(ValueError,"Proposal differs"):
                hybrid.load_inputs(root/"vlm.json",root,root/"result.json")
            report["records"][0]["observations"][0]["proposal"]="no_clear_visible_difference"
            write_json(root/"vlm.json",report)
            (root/records[0]["image"]).write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError,"PNG bytes"):
                hybrid.load_inputs(root/"vlm.json",root,root/"result.json")
