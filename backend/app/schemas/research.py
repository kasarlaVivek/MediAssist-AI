"""Phase 6 transport contracts; exclusively fictional research cases."""
from typing import Annotated, Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator
from ml.clinical.schemas import CaseID

MAX_IMAGE_BYTES=10*1024*1024
MAX_BASE64=4*((MAX_IMAGE_BYTES+2)//3)
MAX_BODY=MAX_BASE64+2*1024*1024
MAX_JSON_BODY=2*1024*1024
Modality=Literal["breast_histopathology","clinical_context_only"]

class StrictRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)

class ReviewQueueRequest(StrictRequest):
    draft: dict
    source_proposals: dict
    previous_review: dict | None=None

class ClinicalRequest(StrictRequest):
    draft: dict
    review: dict | None=None
    original_draft: dict | None=None
    proposals: dict | None=None

    @model_validator(mode="after")
    def provenance_pair(self):
        if (self.original_draft is None)!=(self.proposals is None):
            raise ValueError("Supply both provenance artifacts or neither.")
        return self

class AssessmentRequest(StrictRequest):
    data_mode: Literal["synthetic"]
    case_id: CaseID
    modality: Modality
    image_base64: Annotated[str,Field(min_length=1,max_length=MAX_BASE64)] | None=None
    vlm_bundle: dict | None=None
    clinical: ClinicalRequest | None=None

    @model_validator(mode="after")
    def consistent_input(self):
        if not self.image_base64 and self.clinical is None:
            raise ValueError("At least one branch is required.")
        if self.vlm_bundle is not None and self.image_base64 is None:
            raise ValueError("VLM bundle requires image bytes.")
        if self.modality=="clinical_context_only" and self.image_base64 is not None:
            raise ValueError("Clinical-only mode cannot include an image.")
        return self
