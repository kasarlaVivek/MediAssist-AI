"""Phase 9.4: geometry, legacy provenance, slice access, and source attachment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import nibabel as nib
from fastapi.testclient import TestClient
from pydantic import SecretStr
from backend.app.main import app
from backend.app.core.config import settings
from backend.app.services import mri, mri_visualization as vis, research
from ml.brain_mri.data import sha_file
from PIL import Image
import io

ID="a"*32
TOKEN="phase94-fixture-token-only-123456789"
HEAD={"Authorization":"Bearer "+TOKEN}
BIN={**HEAD,"Content-Type":"application/octet-stream"}
BASE="/api/v1/mri/assessments/"+ID
URL=BASE+"/visualization-source?data_mode=synthetic&declare_msd_input=yes"

class Phase94Tests(TestCase):
    def setUp(self):
        t=TemporaryDirectory();self.addCleanup(t.cleanup);self.tmp=Path(t.name)
        for k,val in (("phase6_api_token",SecretStr(TOKEN)),("phase85_storage_dir",str(self.tmp/"mri"))):
            p=patch.object(settings,k,val);p.start();self.addCleanup(p.stop)
        self.folder=mri.root()/ID;self.folder.mkdir()
        self.mask=np.zeros((16,18,20),np.uint8);self.mask[2:5,3:6,4:8]=1
        self.affine=np.diag([1.,2.,3.,1.])
        nib.save(nib.Nifti1Image(self.mask,self.affine),self.folder/"prediction.nii.gz")
        x=np.random.default_rng(42).normal(7,1,self.mask.shape+(4,)).astype(np.float32)
        self.source=self.tmp/"input.nii.gz";im=nib.Nifti1Image(x,self.affine);im.header.set_xyzt_units("mm");nib.save(im,self.source)
        self.base={"schema_version":"phase8.6-mri-assessment-v1","research_case_id":"SYN-MRI-001","status":"research_review_required","data_mode":"synthetic_research","declared_modality":"brain_mri","image_case_relation":"synthetic_unlinked",
                   "segmentation":{"predicted_foreground_voxels":36,"canonical_shape":[16,18,20],"preview_axial_index":4,"input_sha256":sha_file(self.source)}}
        self.path=self.folder/"assessment.json";self.path.write_text(json.dumps(self.base));self.original=self.path.read_bytes()
        self.mask_before=(self.folder/"prediction.nii.gz").read_bytes()
        self.c=TestClient(app);self.addCleanup(self.c.close)
    def get(self):return self.c.get(BASE,headers=HEAD).json()
    def test_legacy_mask_only_and_exact_attachment(self):
        initial=self.get();v=initial["mri_visualization"];rid=initial["report_id"]
        self.assertEqual(v["status"],"mask_only");self.assertIsNone(v["measurement"]["annotation_volume_cm3"])
        for plane,index in (("axial",19),("coronal",17),("sagittal",15)):
            r=self.c.get(BASE+f"/visualization/{plane}/{index}",headers=HEAD)
            self.assertEqual(r.status_code,200,r.text if r.status_code!=200 else "")
            self.assertEqual(Image.open(io.BytesIO(r.content)).format,"PNG")
        self.assertEqual(self.c.get(BASE+"/visualization/axial/20",headers=HEAD).status_code,422)
        self.assertEqual(self.c.get(BASE+"/visualization/axial/-1",headers=HEAD).status_code,422)
        self.assertEqual(self.c.get(BASE+"/visualization/invalid/0",headers=HEAD).status_code,422)
        self.assertEqual(self.c.get(BASE+"/visualization/axial/0").status_code,401)
        self.assertEqual(self.c.post(URL,headers=BIN,content=b"not original").status_code,422)
        self.assertFalse((self.folder/vis.FILE).exists())
        with patch("ml.brain_mri.run.infer",side_effect=AssertionError("no inference")):
            r=self.c.post(URL,headers=BIN,content=self.source.read_bytes())
        self.assertEqual(r.status_code,200,r.text)
        out=r.json();v=out["mri_visualization"]
        self.assertEqual(v["status"],"flair_and_mask_available")
        self.assertAlmostEqual(v["measurement"]["annotation_volume_cm3"],.216)
        self.assertEqual(v["measurement"]["voxel_volume_mm3"],6.)
        self.assertEqual(v["measurement"]["units_source"],"nifti_header_mm")
        self.assertEqual(v["classification_status"],"not_performed")
        self.assertEqual(out["report_id"],rid);self.assertEqual(self.get(),out)
        self.assertEqual(self.path.read_bytes(),self.original)
        self.assertEqual((self.folder/"prediction.nii.gz").read_bytes(),self.mask_before)
        self.assertEqual(sorted(x.name for x in self.folder.iterdir()),["assessment.json",vis.FILE,"prediction.nii.gz"])
        p=self.c.get(BASE+"/visualization/axial/5",headers=HEAD)
        self.assertEqual(p.status_code,200);self.assertGreater(Image.open(io.BytesIO(p.content)).width,500)
    def test_declared_mm_legacy_and_geometry_mismatch(self):
        v={"operator_declaration":"authorized_deidentified_skull_stripped_coregistered_msd_order_mm","header_spatial_units":"unknown","canonical_voxel_spacing_mm":[1.,2.,3.]}
        self.base["input_review"]={"mode":"compatible_research","validation":v}
        self.path.write_text(json.dumps(self.base))
        result=self.get()["mri_visualization"]["measurement"]
        self.assertEqual(result["units_source"],"operator_declared_mm")
        self.assertAlmostEqual(result["annotation_volume_cm3"],.216)
        v["canonical_voxel_spacing_mm"]=[1,1,1];self.path.write_text(json.dumps(self.base))
        self.assertIsNone(self.get()["mri_visualization"]["measurement"]["annotation_volume_cm3"])
    def test_corruption_preserves_report(self):
        r=self.c.post(URL,headers=BIN,content=self.source.read_bytes());self.assertEqual(r.status_code,200,r.text)
        p=self.folder/vis.FILE;raw=p.read_bytes();p.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        v=self.get()["mri_visualization"];self.assertEqual(v["status"],"mask_only_cache_invalid")
        self.assertEqual(self.c.get(BASE+"/visualization/axial/4",headers=HEAD).status_code,200)
        (self.folder/"prediction.nii.gz").write_bytes(b"tamper")
        self.assertEqual(self.get()["mri_visualization"]["status"],"mask_unavailable")
        self.assertEqual(self.c.get(BASE+"/visualization/axial/4",headers=HEAD).status_code,422)
        self.assertEqual(self.path.read_bytes(),self.original)
    def test_existing_context_and_evidence_unchanged(self):
        ctx={"case_id":"SYN-MRI-001","data_mode":"synthetic","modality":"brain_mri","image_case_relation":"synthetic_unlinked","reviewed_context":True,"reviewer_mode":"synthetic_demo","age":45,"symptoms":[{"concept":"headache","presence":"present"}]}
        r=self.c.post(BASE+"/neurological-context",headers=HEAD,json=ctx)
        self.assertEqual(r.status_code,200,r.text)
        rev=r.json()["neurological_revision"]
        r=self.c.post(BASE+"/neurological-evidence",headers=HEAD,json={"case_id":ctx["case_id"],"expected_revision":rev})
        self.assertEqual(r.status_code,200,r.text)
        before=r.json()
        files={f:(self.folder/f).read_bytes() for f in ("assessment.json","neurological_context.json","neurological_evidence.json","prediction.nii.gz")}
        r=self.c.post(URL,headers=BIN,content=self.source.read_bytes())
        self.assertEqual(r.status_code,200,r.text)
        for k in ("clinical_context","neurological_revision","medical_evidence","report_id","segmentation"):
            self.assertEqual(before[k],r.json()[k])
        for f,b in files.items():self.assertEqual((self.folder/f).read_bytes(),b)

    def test_attachment_protected_and_quota(self):
        self.assertEqual(self.c.post(URL,content=self.source.read_bytes()).status_code,401)
        self.assertEqual(self.c.post(URL,headers=HEAD,content=b"bad").status_code,415)
        with patch.object(research,"MAX_RESULT_BYTES",400):
            # Existing mask/cache size must not overwrite original data.
            r=self.c.post(URL,headers=BIN,content=self.source.read_bytes())
            self.assertEqual(r.status_code,507,r.text)
        self.assertEqual(self.path.read_bytes(),self.original)
