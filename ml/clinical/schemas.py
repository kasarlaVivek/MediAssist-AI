"""Typed, synthetic-only clinical intake contracts; not a diagnostic model."""
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
CaseID = Annotated[str, StringConstraints(pattern=r"^SYN-[A-Z0-9-]{1,40}$")]
Source = Literal["clinician_entered", "patient_reported_to_clinician", "unknown"]
Presence = Literal["present", "absent", "unknown", "not_assessed"]
Concept = Literal["breast_lump", "breast_pain", "breast_swelling", "breast_skin_change",
                  "nipple_discharge", "nipple_change", "axillary_lump", "fever", "fatigue",
                  "unexplained_weight_loss", "other"]
Site = Literal["breast", "axilla", "general", "other", "unknown"]
Laterality = Literal["left", "right", "bilateral", "unknown", "not_applicable"]
Severity = Literal["mild", "moderate", "severe", "unknown", "not_assessed"]
Progression = Literal["improving", "stable", "worsening", "unknown", "not_assessed"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)


class Duration(StrictModel):
    value: Annotated[int, Field(ge=1, le=10000)]
    unit: Literal["hours", "days", "weeks", "months", "years"]


class Symptom(StrictModel):
    concept: Concept
    other_label: ShortText | None = None
    presence: Presence = "unknown"
    site: Site = "unknown"
    laterality: Laterality = "unknown"
    onset: ShortText | None = None  # clinician-entered, relative timing only
    duration: Duration | None = None
    severity: Severity = "not_assessed"
    progression: Progression = "not_assessed"
    source: Source = "unknown"

    @model_validator(mode="after")
    def consistency(self):
        if (self.concept == "other") != (self.other_label is not None):
            raise ValueError("other_label is required only for the 'other' concept")
        if self.presence == "absent" and (self.duration is not None or self.onset is not None
                or self.severity not in ("unknown", "not_assessed")
                or self.progression not in ("unknown", "not_assessed")):
            raise ValueError("Absent current symptoms cannot have current timing/severity/progression; record past symptoms in history.")
        if self.site == "general" and self.laterality in ("left", "right", "bilateral"):
            raise ValueError("General symptoms cannot have laterality.")
        if self.concept.startswith(("breast_", "nipple_")) and self.site not in ("breast", "unknown"):
            raise ValueError("Breast-specific symptom has incompatible site.")
        if self.concept == "axillary_lump" and self.site not in ("axilla", "unknown"):
            raise ValueError("Axillary symptom has incompatible site.")
        return self


class HistoryEntry(StrictModel):
    category: Literal["past_condition", "procedure", "family_history", "medication", "allergy",
                      "examination", "prior_investigation", "other"]
    topic: Literal["unspecified", "family_breast_cancer", "prior_breast_biopsy",
                   "prior_breast_imaging", "prior_breast_condition"] = "unspecified"
    statement: Text
    source: Source = "unknown"
    timing: ShortText | None = None
    status: Presence = "unknown"

    @model_validator(mode="after")
    def topic_category(self):
        categories = {"family_breast_cancer": "family_history",
                      "prior_breast_biopsy": "procedure",
                      "prior_breast_imaging": "prior_investigation",
                      "prior_breast_condition": "past_condition"}
        required = categories.get(self.topic)
        if required is not None and self.category != required:
            raise ValueError("History topic is incompatible with category.")
        return self


class Note(StrictModel):
    text: Text
    source: Source = "unknown"


class CaseInput(StrictModel):
    # Deliberately no names, contact details, MRNs or real patient records.
    data_mode: Literal["synthetic"]
    case_id: CaseID
    modality: Literal["breast_histopathology", "clinical_context_only"] = "breast_histopathology"
    image_case_relation: Literal["synthetic_unlinked", "no_image", "unverified"] = "unverified"
    age: Annotated[int, Field(ge=0, le=120)] | None = None
    presenting_concern: Text | None = None
    symptoms: list[Symptom] = Field(default_factory=list, max_length=40)
    symptom_notes: list[Note] = Field(default_factory=list, max_length=40)
    history: list[HistoryEntry] = Field(default_factory=list, max_length=40)

    @model_validator(mode="after")
    def relation(self):
        if self.modality == "clinical_context_only" and self.image_case_relation != "no_image":
            raise ValueError("Clinical-context-only requires no_image relation.")
        return self


class Decision(StrictModel):
    candidate_id: Annotated[str, StringConstraints(pattern=r"^(structured|note)-[0-9]{3}$")]
    action: Literal["accept", "replace", "unresolved", "discard"]
    replacement: Symptom | None = None

    @model_validator(mode="after")
    def replacement_valid(self):
        if (self.action == "replace") != (self.replacement is not None):
            raise ValueError("Replacement is required only for action=replace.")
        return self


class ReviewDecisions(StrictModel):
    draft_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    reviewed_context: Literal[True]
    # This is an explicit simulated review, NOT verified professional identity.
    reviewer_mode: Literal["synthetic_demo"]
    decisions: list[Decision] = Field(max_length=80)
