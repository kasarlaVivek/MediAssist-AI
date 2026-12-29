from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import io
import numpy as np
from PIL import Image
from ml.brain_classifier import common,prepare,train,infer

def row(sid,label,pid,a=None):
    a=np.random.default_rng(sid).integers(0,256,(512,512),dtype=np.uint8) if a is None else a
    return {"slice_id":sid,"label":label,"patient_sha256":common.digest(pid),"pixel_sha256":common.pixel_sha(a),"model_pixel_sha256":common.pixel_sha(common.model_pixels(a))}
def manifest(splits):
    m={"schema_version":common.SCHEMA,"dataset_doi":common.DOI,"classes":common.CLASSES,"preprocess":common.PREPROCESS,"split_seed":common.SEED,"splits":splits}
    m["manifest_sha256"]=common.digest(m);return m
def write_bundle(root,m,probs,checkpoint=b"fixture"):
    (root/"best.pt").write_bytes(checkpoint);common.write_json(root/"manifest.json",m)
    t=train.evaluate_probs(m["splits"]["test"],probs)
    e={"schema_version":common.SCHEMA,"dataset_doi":common.DOI,"manifest_sha256":m["manifest_sha256"],"checkpoint_sha256":common.sha_file(root/"best.pt"),"checkpoint_epoch":1,"temperature":1.,
        "test":t,"test_predictions":[{"slice_id":r["slice_id"],"scores":p.tolist()} for r,p in zip(m["splits"]["test"],probs)],"research_gate":{**common.GATE,"passed":train.gate(t),"clinical_validation":False}}
    common.write_json(root/"evaluation.json",e)
    b={"schema_version":common.SCHEMA,"dataset_doi":common.DOI,"manifest_sha256":m["manifest_sha256"],"files":{f:common.sha_file(root/f) for f in ("best.pt","manifest.json","evaluation.json")},"research_gate_passed":train.gate(t),"clinical_validation":False}
    b["bundle_sha256"]=common.digest(b);common.write_json(root/"bundle.json",b)
    return e,b

class Phase95Tests(TestCase):
    def test_patient_and_duplicate_group_split(self):
        rows=[row(1+i+20*c,c,f"{c}-{i}") for c in range(3) for i in range(12)]
        duplicate={**rows[0],"slice_id":70,"patient_sha256":common.digest("another-patient")}
        rows.append(duplicate)
        a=prepare.split_rows(rows);self.assertEqual(a,prepare.split_rows(rows))
        common.audit_manifest(manifest(a),strict=False)
        self.assertTrue(any({rows[0]["patient_sha256"],duplicate["patient_sha256"]}<={r["patient_sha256"] for r in rs} for rs in a.values()))
        with self.assertRaises(ValueError):prepare.split_rows(rows+[{**duplicate,"slice_id":71,"label":1}])
    def test_leakage_and_input_policy(self):
        a=np.random.default_rng(9000).integers(0,256,(512,512),dtype=np.uint8)
        splits={s:[row(i*10+j+1,j,f"{s}{j}",a if i==2 and j==0 else None) for j in range(3)] for i,s in enumerate(common.SPLITS)}
        m=manifest(splits)
        self.assertEqual(common.match_input(a,m,"approved_held_out")["status"],"exact_held_out_slice")
        novel=np.random.default_rng(900).integers(0,256,(512,512),dtype=np.uint8)
        with self.assertRaises(ValueError):common.match_input(novel,m,"approved_held_out")
        self.assertEqual(common.match_input(novel,m,"compatible_research")["status"],"compatible_declared_unvalidated")
        splits["train"][0]["patient_sha256"]=splits["test"][0]["patient_sha256"]
        with self.assertRaises(ValueError):common.audit_manifest(manifest(splits),strict=False)
    def test_normalization_uses_whole_image(self):
        x=np.arange(512*512,dtype=np.float32).reshape(512,512);a=common.normalize(x)
        self.assertEqual(a.dtype,np.uint8);self.assertEqual(a[0,0],0)
        b=io.BytesIO();Image.fromarray(a).save(b,format="PNG");self.assertTrue(np.array_equal(common.read_png(b.getvalue()),a))
        with self.assertRaises(ValueError):common.normalize(np.zeros((512,512)))
        with self.assertRaises(ValueError):common.read_png(b"invalid png")
    def test_gate_registry_checks_test_predictions(self):
        splits={"train":[row(i+1,i,f"tr{i}") for i in range(3)],"val":[row(i+4,i,f"va{i}") for i in range(3)],"test":[row(i+7,i%3,f"te{i}") for i in range(30)]}
        m=manifest(splits)
        p=np.full((30,3),.05);p[np.arange(30),np.arange(30)%3]=.9
        with TemporaryDirectory() as d,patch.object(infer,"audit_manifest",side_effect=lambda x:common.audit_manifest(x,strict=False)):
            root=Path(d);e,b=write_bundle(root,m,p)
            self.assertTrue(train.gate(e["test"]));self.assertEqual(infer.registry(root)[2],b)
            (root/"best.pt").write_bytes(b"tamper")
            with self.assertRaises(ValueError):infer.registry(root)
            # Gate fails even when bundle integrity is valid.
            bad=np.tile([.9,.05,.05],(30,1));write_bundle(root,m,bad)
            with self.assertRaises(ValueError):infer.registry(root)
    def test_validation_temperature_and_patient_aggregation(self):
        rows=[row(i+1,i%3,f"p{i%3}") for i in range(9)]
        logits=np.eye(3)[np.arange(9)%3]*2
        t=train.temperature(rows,logits)
        self.assertTrue(.5<=t<=3.)
        report=train.evaluate_rows(rows,logits,t)
        self.assertEqual(report["slice"]["samples"],9);self.assertEqual(report["patient_mean_scores"]["samples"],3)
        self.assertFalse(train.gate(report))

    def test_original_range_archives_and_license_fallback(self):
        files=[{"name":n,"size":123,"computed_md5":f"{i+1:032x}"} for i,n in enumerate(common.ARCHIVE_NAMES)]
        v5={"id":1512427,"version":5,"doi":common.DOI,"license":{"name":None,"url":None,"value":None},"files":files}
        latest={**v5,"version":8,"doi":"10.6084/m9.figshare.1512427.v8","license":{"name":"CC BY 4.0"}}
        def get(url):
            if url==prepare.API:return v5
            if "datacite" in url: return {"data":{"attributes":{"doi":common.DOI,"rightsList":[]}}}
            return latest
        with patch.object(prepare,"metadata",side_effect=get):
            _,e=prepare.source_metadata()
            source=[{**r,"sha256":"a"*64} for r in prepare.archive_metadata(v5).values()]
            self.assertTrue(common.valid_source_files(source))
            self.assertTrue(common.valid_license_evidence(e,source))
            self.assertEqual(e["method"],"figshare_identical_licensed_archives")
            latest["files"]=[{**f,"size":124} for f in files]
            with self.assertRaisesRegex(ValueError,"fingerprints differ"):prepare.source_metadata()
        with patch.object(prepare,"metadata",side_effect=[v5,{"data":{"attributes":{"doi":common.DOI,"rightsList":[{"rightsUri":common.LICENSE_URL}]}}}]):
            _,e=prepare.source_metadata()
            self.assertEqual(e["method"],"datacite_v5")
            self.assertTrue(common.valid_license_evidence(e,source))
        v5["license"]={"name":"CC BY 4.0"}
        with patch.object(prepare,"metadata",return_value=v5):
            _,e=prepare.source_metadata()
            self.assertEqual(e["method"],"figshare_v5")
            self.assertTrue(common.valid_license_evidence(e,source))
        source[0]["name"]="brainTumorDataPublic_1.zip"
        self.assertFalse(common.valid_source_files(source))

    def test_datacite_v5_legalcode_license(self):
        files=[{"name":n,"size":123,"computed_md5":f"{i+1:032x}"} for i,n in enumerate(common.ARCHIVE_NAMES)]
        v5={"id":1512427,"version":5,"doi":common.DOI,"license":{"name":None,"url":None,"value":None},"files":files}
        rights={"rights":"Creative Commons Attribution 4.0 International","rightsUri":common.LICENSE_URL+"legalcode","rightsIdentifier":"cc-by-4.0","rightsIdentifierScheme":"SPDX"}
        datacite={"data":{"attributes":{"doi":common.DOI,"rightsList":[rights]}}}
        with patch.object(prepare,"metadata",side_effect=[v5,datacite]):
            _,e=prepare.source_metadata()
            self.assertEqual(e["method"],"datacite_v5")
            self.assertEqual(e["url"],common.LICENSE_URL)
            source=[{**r,"sha256":"a"*64} for r in prepare.archive_metadata(v5).values()]
            self.assertTrue(common.valid_license_evidence(e,source))
        rights["rightsUri"]="https://creativecommons.org/licenses/by-sa/4.0/legalcode"
        with patch.object(prepare,"metadata",side_effect=[v5,datacite,OSError("No fallback")]):
            with self.assertRaises(OSError):prepare.source_metadata()

    def test_figshare_download_uses_official_snake_case_url(self):
        import hashlib
        data={f"https://ndownloader.figshare.com/files/{i+1}":n.encode() for i,n in enumerate(common.ARCHIVE_NAMES)}
        files=[{"name":name,"download_url":url,"size":len(data[url]),"computed_md5":hashlib.md5(data[url]).hexdigest()}
               for name,url in zip(common.ARCHIVE_NAMES,data)]
        evidence={"method":"datacite_v5","doi":common.DOI,"license":"CC BY 4.0","url":common.LICENSE_URL}
        with TemporaryDirectory() as d,patch.object(prepare,"source_metadata",return_value=({"files":files},evidence)),patch.object(prepare.urllib.request,"urlopen",side_effect=lambda url,timeout:io.BytesIO(data[url])):
            out=Path(d)/"archives"
            prepare.download(out)
            receipt=common.read_json(out/"source.json")
            self.assertTrue(common.valid_source_files(receipt["files"]))
            self.assertTrue(common.valid_license_evidence(receipt["license_evidence"],receipt["files"]))
            for r in receipt["files"]:self.assertEqual(common.sha_file(out/r["name"]),r["sha256"])

    def test_native_size_normalization(self):
        a=np.arange(256*256,dtype=np.float32).reshape(256,256)
        out=common.normalize(a)
        self.assertEqual(out.shape,(512,512))
        self.assertEqual(out.dtype,np.uint8)
        self.assertEqual(common.PREPROCESS["native_sizes"],[[256,256],[512,512]])
        for bad in (np.zeros((128,128)), np.full((256,256),np.nan), np.zeros((256,512))):
            with self.assertRaises(ValueError):common.normalize(bad)
