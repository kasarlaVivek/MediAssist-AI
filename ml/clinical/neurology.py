"""Phase 9.1: typed adult fictional neurological intake, independent of MRI."""
from typing import Annotated, Literal
from pydantic import Field, StringConstraints, model_validator
from ml.clinical.schemas import StrictModel, CaseID, Presence, Source, Severity, Progression, Laterality, ShortText, Text

Concept = Literal["headache","seizure","nausea_vomiting","vision_change","weakness","speech_change","cognitive_change","balance_change","sensory_change","drowsiness","other"]
HistoryTopic = Literal["prior_brain_imaging","prior_brain_biopsy","prior_neurological_exam","past_neurological_condition","family_history","medication","allergy","other"]
Hash = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]

class NeuroSymptom(StrictModel):
    concept: Concept
    other_label: ShortText | None = None
    presence: Presence
    timing: ShortText | None = None
    severity: Severity = "not_assessed"
    progression: Progression = "not_assessed"
    laterality: Laterality = "unknown"
    source: Source = "unknown"

    @model_validator(mode="after")
    def consistency(self):
        if (self.concept=="other") != (self.other_label is not None):
            raise ValueError("Other symptom requires its own label.")
        if self.presence!="present" and (self.timing is not None or self.severity not in ("unknown","not_assessed") or self.progression not in ("unknown","not_assessed") or self.laterality not in ("unknown","not_applicable")):
            raise ValueError("Only confirmed present symptoms can have current attributes.")
        return self

class NeuroHistory(StrictModel):
    topic: HistoryTopic
    status: Presence
    statement: Text
    timing: ShortText | None = None
    source: Source = "unknown"

class NeuroContext(StrictModel):
    case_id: CaseID
    data_mode: Literal["synthetic"]
    modality: Literal["brain_mri","brain_t1ce_2d_slice"]
    image_case_relation: Literal["synthetic_unlinked"]
    reviewed_context: Literal[True]
    reviewer_mode: Literal["synthetic_demo"]
    age: Annotated[int, Field(ge=18,le=120)] | None = None
    presenting_concern: Text | None = None
    symptoms: list[NeuroSymptom] = Field(default_factory=list,max_length=20)
    history: list[NeuroHistory] = Field(default_factory=list,max_length=20)
    expected_revision: Hash | None = None

    @model_validator(mode="after")
    def validate_entries(self):
        keys=[(s.concept,(s.other_label or "").casefold()) for s in self.symptoms]
        if len(keys)!=len(set(keys)):
            raise ValueError("Duplicate or conflicting symptom; reconcile before confirming.")
        keys=[(h.topic,h.statement.casefold(),(h.timing or "").casefold()) for h in self.history]
        if len(keys)!=len(set(keys)):
            raise ValueError("Duplicate or contradictory history statement; reconcile before confirming.")
        if self.age is None and self.presenting_concern is None and not self.symptoms and not self.history:
            raise ValueError("Enter at least one context item or leave the MRI report image-only.")
        return self

class ClearContext(StrictModel):
    case_id: CaseID
    expected_revision: Hash

def summarize(ctx):
    """Deterministic inventory only: never infer symptoms from notes or images."""
    counts={key:sum(s.presence==key for s in ctx.symptoms) for key in ("present","absent","unknown","not_assessed")}
    history_counts={key:sum(h.status==key for h in ctx.history) for key in ("present","absent","unknown","not_assessed")}
    return {"symptom_counts":counts,"history_counts":history_counts,
            "present_symptoms":[s.other_label or s.concept for s in ctx.symptoms if s.presence=="present"],
            "unresolved_symptoms":[s.other_label or s.concept for s in ctx.symptoms if s.presence in ("unknown","not_assessed")],
            "age_supplied":ctx.age is not None,"presenting_concern_supplied":ctx.presenting_concern is not None,
            "free_text_interpretation":"not_performed",
            "warning":"Counts summarize operator-confirmed fictional entries only; unlisted symptoms are not assumed absent. No diagnostic or urgency prediction."}
