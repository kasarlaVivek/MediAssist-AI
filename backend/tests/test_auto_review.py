from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.core.config import settings
from backend.app.core import guests
from backend.app.services import note_assistant, research
from ml.clinical.schemas import CaseInput


def intake(text):
    return CaseInput(data_mode="synthetic", case_id="SYN-BREAST-B", image_case_relation="synthetic_unlinked",
                     symptom_notes=[{"text":text,"source":"clinician_entered"}])


class AssistanceTests(TestCase):
    def test_auto_does_not_modify_draft_or_assume_presence(self):
        case = intake("I feel tired all day")
        with patch.object(note_assistant, "classify", return_value="fatigue"):
            data = research.assisted_intake(case)
        self.assertEqual(data["draft"], research.intake(case)["draft"])
        suggestion = data["assistant"]["suggestions"]["note-001"]
        self.assertEqual(suggestion["presence"], "unknown")
        self.assertEqual(suggestion["concept"], "fatigue")
        self.assertIsNone(data["draft"]["candidates"][0]["candidate"])

    def test_unavailable_or_unrelated_model_output(self):
        case = intake("I feel tired all day")
        with patch.object(note_assistant, "classify", side_effect=OSError("test")):
            self.assertEqual(research.assisted_intake(case)["assistant"]["status"], "unavailable")
        with patch.object(note_assistant, "classify", return_value="breast_lump"):
            self.assertEqual(research.assisted_intake(case)["assistant"]["suggestions"], {})

    def test_simple_negation_and_ambiguous_notes(self):
        with patch.object(note_assistant, "classify") as model:
            result = research.assisted_intake(intake("No fever"))
            self.assertEqual(result["draft"]["candidates"][0]["candidate"]["presence"],"absent")
            self.assertFalse(research.assisted_intake(intake("Breast pain and fatigue"))["assistant"]["suggestions"])
            model.assert_not_called()

    def test_guest_custom_review_must_match_sample_and_draft(self):
        with patch.object(settings,"demo_samples_dir",Path(".")), patch.object(guests,"visits",{}), TestClient(app) as c:
            token = c.post("/api/v1/guest").json()["token"]
            self.addCleanup(guests.visits[token].directory.cleanup)
            c.headers["Authorization"]="Bearer "+token
            base="/api/v1/guided/"
            custom={"case":intake("No fever").model_dump(mode="json"), "fictional":True}
            for false in (False,1,"true"):
                self.assertEqual(c.post(base+"prepare",json={**custom,"fictional":false}).status_code,422)
            data = c.post(base+"prepare",json=custom)
            self.assertEqual(data.status_code,200,data.text)
            review = data.json()["review_template"]
            payload = {"sample":"breast-b","custom":custom,"review":review}
            self.assertEqual(c.post(base+"preview",json=payload).status_code,422)
            review["reviewed_context"]=True
            review["decisions"][0]["action"]="accept"
            self.assertEqual(c.post(base+"preview",json={**payload,"sample":"breast-a"}).status_code,422)
            self.assertEqual(c.post(base+"preview",json=payload).status_code,200)
            custom["case"]["symptom_notes"][0]["text"]="Fever"
            self.assertEqual(c.post(base+"preview",json=payload).status_code,422)
