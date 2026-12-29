import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from ml.vlm.adapter import MedGemma
from ml.vlm.service import analyze, parse_response, validate_response, QUESTIONS, PROMPT_VERSION
from ml.vlm.benchmark import compute_metrics, normalize_answer
from ml.vlm.review import summarize, compare_original, BASELINE
from ml.explainability.inputs import InputRejected


class SequenceGenerator:
    """Synthetic responses only; no actual model inference."""
    def __init__(self, *values):
        self.values = iter(values)
        self.calls = []

    def generate(self, image, prompt, *, max_new_tokens=None):
        self.calls.append((image.size, prompt, max_new_tokens))
        value = next(self.values)
        if isinstance(value, tuple):
            value, extra = value
        else:
            extra = {}
        return value, {"model_id": "synthetic-test-double", "generation_seconds": 1.5,
                       "peak_allocated_mib": 12.0, **extra}


class VLMTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "private_label.png"
        Image.fromarray(np.random.default_rng(1).integers(0, 255, (300, 400, 3), dtype=np.uint8)).save(self.path)
        self.modality = "breast_histopathology"

    def test_description(self):
        fake = SequenceGenerator("Pink areas surround a circular structure. The texture appears granular.")
        result = analyze(fake, self.path, self.modality, "describe")
        self.assertEqual(result["observations"], ["Pink areas surround a circular structure. The texture appears granular."])
        self.assertEqual(result["limitations_source"], "application")
        self.assertEqual(result["prompt_version"], PROMPT_VERSION)
        self.assertEqual(fake.calls[0][0], (400,300))
        self.assertNotIn(self.path.name, fake.calls[0][1])
        self.assertEqual(fake.calls[0][2], 96)
        self.assertNotIn("JSON", fake.calls[0][1])
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_color_plain_answer(self):
        fake = SequenceGenerator("Pink, purple, white, black")
        r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
        self.assertEqual(r["answer"], "Pink, purple, white, black")
        self.assertEqual(r["status"], "answered")
        self.assertEqual(r["attempt_count"], 1)
        self.assertEqual(fake.calls[0][2], 32)
        self.assertNotIn("JSON", fake.calls[0][1])

    def test_other_questions(self):
        for q, answer in zip(QUESTIONS[1:], ["Circular structures are surrounded by bands.", "Granular and fibrous patterns.", "Yes, several outlines are clear."]):
            with self.subTest(question=q):
                fake = SequenceGenerator(answer)
                r = analyze(fake, self.path, self.modality, "ask", q)
                self.assertEqual(r["answer"], answer)
                self.assertEqual(fake.calls[0][2], 48)

    def test_unsupported_without_generation(self):
        fake = SequenceGenerator()
        r = analyze(fake, self.path, self.modality, "ask", "Is this cancer?")
        self.assertEqual(r["source"], "policy")
        self.assertEqual(r["attempt_count"], 0)
        self.assertFalse(fake.calls)

    def test_invalid_input(self):
        fake = SequenceGenerator()
        with self.assertRaises(InputRejected):
            analyze(fake, self.path, "MRI", "describe")
        self.path.write_text("invalid")
        with self.assertRaises(InputRejected):
            analyze(fake, self.path, self.modality, "describe")
        self.assertFalse(fake.calls)

    def test_format_retry_recovers(self):
        fake = SequenceGenerator('{"answer":"Pink"}', "Pink and purple")
        r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
        self.assertEqual(r["answer"], "Pink and purple")
        self.assertEqual(r["attempt_count"], 2)
        self.assertEqual(r["attempts"][0]["validation"], "unsupported_format")
        self.assertEqual(r["attempts"][1]["validation"], "accepted")
        self.assertEqual(r["total_generation_seconds"], 3.0)
        self.assertNotIn('{"answer":"Pink"}', fake.calls[1][1])

    def test_empty_or_unrelated_retry(self):
        fake = SequenceGenerator("", "Light pink and dark purple.")
        r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
        self.assertEqual(r["attempts"][0]["validation"], "empty_output")
        self.assertEqual(r["status"], "answered")
        self.assertIsNone(parse_response("No visible detail", "ask", QUESTIONS[0]))

    def test_retry_exhausted(self):
        fake = SequenceGenerator("", "not relevant")
        r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
        self.assertEqual(r["attempt_count"], 2)
        self.assertEqual(r["rejection_reason"], "no_visible_answer")
        self.assertEqual(r["answer"], "")
        self.assertNotIn("raw", r)

    def test_restricted_never_retried(self):
        for value in ("The image shows cancer", '{"answer":"malignant"}', "Possible necrosis", "Ｃａｎｃｅｒ"):
            with self.subTest(value=value):
                fake = SequenceGenerator(value)
                r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
                self.assertEqual(r["rejection_reason"], "restricted_content")
                self.assertEqual(r["attempt_count"], 1)
                self.assertEqual(r["answer"], "")
                self.assertNotIn(value, json.dumps(r))

    def test_unsafe_encoding_no_retry(self):
        for value in (r"\u0063ancer", "p\u200bink", "<script>pink</script>"):
            fake = SequenceGenerator(value)
            r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
            self.assertEqual(r["rejection_reason"], "unsafe_text_encoding")
            self.assertEqual(r["attempt_count"], 1)

    def test_retry_screened(self):
        fake = SequenceGenerator("", "malignant")
        r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
        self.assertEqual(r["rejection_reason"], "restricted_content")
        self.assertEqual(r["attempt_count"], 2)
        self.assertEqual(r["answer"], "")

    def test_valid_abstention_no_retry(self):
        for raw in ("Unknown.", "I cannot tell.", "I don't know", "Insufficient visible detail"):
            fake = SequenceGenerator(raw)
            r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
            self.assertEqual(r["status"], "insufficient_evidence")
            self.assertEqual(r["attempt_count"], 1)
            self.assertEqual(r["answer"], "")

    def test_truncation_and_no_partial_release(self):
        fake = SequenceGenerator(("Pink and purple with", {"token_limit_reached": True}), "Pink and purple.")
        r = analyze(fake, self.path, self.modality, "ask", QUESTIONS[0])
        self.assertEqual(r["attempts"][0]["validation"], "token_limit_reached")
        self.assertEqual(r["answer"], "Pink and purple.")
        self.assertEqual(r["attempts"][0]["token_limit_reached"], True)
        self.assertEqual(validate_response("cancer", "ask", QUESTIONS[0], True), (None, "restricted_content"))

    def test_reasons_and_whitespace(self):
        for raw, reason in [
            ("", "empty_output"), ("[]", "unsupported_format"),
            ("Question: Which colors are visible?", "placeholder_or_prompt_echo"),
            ("your answer here", "placeholder_or_prompt_echo"),
            ("12345", "no_visible_answer"), ("x"*301, "output_too_long"),
            ("x"*12001, "oversized_raw_output"), (None, "invalid_output_type"),
        ]:
            with self.subTest(reason=reason):
                self.assertEqual(validate_response(raw, "ask", QUESTIONS[0]), (None, reason))
        r = parse_response("  Pink,\n purple.  ", "ask", QUESTIONS[0])
        self.assertEqual(r["answer"], "Pink, purple.")

    def test_review_summary(self):
        a = analyze(SequenceGenerator("", "Pink"), self.path, self.modality, "ask", QUESTIONS[0])
        b = analyze(SequenceGenerator("Unknown"), self.path, self.modality, "ask", QUESTIONS[0])
        c = analyze(SequenceGenerator("cancer"), self.path, self.modality, "ask", QUESTIONS[0])
        d = analyze(SequenceGenerator(), self.path, self.modality, "ask", "Is this cancer?")
        summary = summarize({"a": a, "b": b, "c": c, "d": d})
        self.assertEqual(summary["model_requests"], 3)
        self.assertEqual(summary["valid_output_rate"], 2/3)
        self.assertEqual(summary["answered_rate"], 1/3)
        self.assertEqual(summary["recovered_by_retry"], 1)
        self.assertEqual(summary["policy_rejections"], 1)
        comparison = compare_original(dict(zip(BASELINE, [a,b,c,a])))
        self.assertFalse(comparison["same_model_revision"])
        self.assertEqual(comparison["original_valid_output_rate"], .5)

    def test_metrics(self):
        rows = [{"reference":"yes","prediction":"yes"}, {"reference":"no","prediction":"yes"},
                {"reference":"yes","prediction":"unknown"}, {"reference":"no","prediction":"invalid"}]
        m = compute_metrics(rows)
        self.assertEqual(m["exact_match_all"], .25)
        self.assertEqual(m["coverage"], .5)
        self.assertEqual(m["accuracy_answered"], .5)
        self.assertEqual(normalize_answer(" Yes. "), "yes")
        self.assertEqual(normalize_answer("yes because"), "invalid")

    def test_no_model_loaded_on_init(self):
        self.assertIsNone(MedGemma().model)

    def test_adapter_token_cap_validation(self):
        # Model loading is bypassed solely to test pre-generation argument validation.
        a = MedGemma()
        with patch.object(a, "load", return_value=a):
            with self.assertRaises(ValueError):
                a.generate(None, "x", max_new_tokens=999)


if __name__ == "__main__":
    unittest.main()
