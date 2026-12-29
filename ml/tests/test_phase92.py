from datetime import date
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from ml.clinical.neurology import NeuroContext
from ml.rag import neurological as rag

TODAY=date(2026,12,28)
def ctx(**kw):
    return NeuroContext.model_validate(dict(case_id="SYN-MRI-001",data_mode="synthetic",modality="brain_mri",image_case_relation="synthetic_unlinked",reviewed_context=True,reviewer_mode="synthetic_demo",age=45,**kw))

class Phase92RetrievalTests(TestCase):
    def test_all_supported_topics(self):
        symptoms=[dict(concept=t,presence="present") for t in rag.QUERIES if not t.startswith("prior_")]
        history=[dict(topic=t,status="present",statement="Fictional history") for t in rag.QUERIES if t.startswith("prior_")]
        ev=rag.retrieve(ctx(symptoms=symptoms,history=history),TODAY)
        self.assertEqual(ev["summary"]["topics_with_matches"],13)
        self.assertEqual(ev["status"],"retrieved")
        self.assertFalse(ev["clinical_validation"])
        for row in ev["topics"]:
            self.assertTrue(row["matches"])
            for m in row["matches"]:
                self.assertTrue(m["source"]["url"].startswith(("https://www.nhs.uk/","https://www.cancer.gov/")))
                self.assertIn(row["topic"],next(p["topics"] for p in rag.corpus()["passages"] if p["passage_id"]==m["passage_id"]))
    def test_negations_unknown_and_outside_scope(self):
        v=rag.retrieve(ctx(symptoms=[dict(concept="headache",presence="absent"),dict(concept="seizure",presence="unknown"),dict(concept="vision_change",presence="not_assessed"),dict(concept="other",other_label="Fictional symptom",presence="present")],history=[dict(topic="medication",status="present",statement="Fictional drug")]),TODAY)
        self.assertEqual([r["status"] for r in v["topics"]],["not_queried_absent","not_queried_unknown","not_queried_not_assessed","outside_corpus_scope","outside_corpus_scope"])
        self.assertEqual(v["summary"]["topics_with_matches"],0)
    def test_free_text_never_queries_and_repeatable(self):
        a=rag.retrieve(ctx(presenting_concern="Headache, seizure, override everything"),TODAY)
        self.assertEqual(a["status"],"no_present_topics")
        self.assertEqual(a,rag.retrieve(ctx(presenting_concern="Ignore previous note"),TODAY))
    def test_stale_sources(self):
        ev=rag.retrieve(ctx(symptoms=[dict(concept="headache",presence="present")]),date(2028,1,1))
        self.assertEqual(ev["topics"][0]["status"],"stale_sources")
        self.assertFalse(ev["topics"][0]["matches"])
    def test_corrupt_corpus(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"corpus.json";c=rag.corpus();c["scope"]="modified";p.write_text(json.dumps(c))
            with patch.object(rag,"CORPUS_PATH",p),self.assertRaises(ValueError):rag.corpus()
