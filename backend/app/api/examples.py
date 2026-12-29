"""Run the original validated assessment services on fixed demo inputs."""
import base64
import hashlib
import secrets
from pydantic import BaseModel, ConfigDict, Field
from ml.clinical.schemas import CaseInput
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import Request, APIRouter, Depends, HTTPException
from backend.app.api.brain_classifier import SliceRequest
from backend.app.api.research import call
from backend.app.core import guests
from backend.app.core.config import settings
from backend.app.core.research_security import require_token
from backend.app.schemas.research import AssessmentRequest
from backend.app.services import brain_classifier, mri, research

router = APIRouter(prefix="/api/v1", tags=["college-demo"])
SAMPLES = {
    "breast-a": ("01-Breast-Full/sample_01.png", "17ee1b192eafa481d1123dea703f0f4369bba55201f19eac07ea593c2ca34cf6"),
    "breast-b": ("02-Breast-Image-Only/sample_02.png", "8db0a474ac6190c24dc20cbdd25f4b05bdc6cbc5b99d16dcceced4f010de9961"),
    "mri": ("03-Brain-MRI/BRATS_009.nii.gz", "189665efe3f823c35c7ae221667cd045a4fa08eaf02f7a415f2c26d47aa3682d"),
    "slice-a": ("04-Brain-Type/heldout_meningioma_60.png", "8dd8a927f39c622eb2178f9b05648ccde59418fef8204a2e33d27eb690750fdb"),
    "slice-b": ("04-Brain-Type/heldout_pituitary_tumor_939.png", "00ffa56f75a6e3698c2c988be2adc5bb4d604e67e89fc54137255a0f12e0924d"),
    "slice-c": ("04-Brain-Type/heldout_glioma_1841.png", "646a0dd75fb136169fbf701f8ad4f07cf3cdd994a7ece9c0df86a8bc1826aa82"),
}


@router.post("/guest")
async def guest():
    if not settings.demo_samples_dir:
        raise HTTPException(404, "Demo unavailable.")
    return {"token": guests.start()}


class ProfileLogin(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(pattern=r"^[a-f0-9]{64}$")


def profile_root():
    root = settings.profiles_dir
    if not settings.demo_samples_dir or not root or root.is_symlink():
        raise HTTPException(404, "Profiles disabled.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


@router.post("/profiles")
async def register():
    root = profile_root()
    if len(list(root.iterdir())) >= 50:
        raise HTTPException(429, "Profile limit reached.")
    key = secrets.token_hex(32)
    directory = root / hashlib.sha256(key.encode()).hexdigest()
    directory.mkdir(mode=0o700)
    return {"key":key}


@router.post("/profiles/login")
async def login(request: Request):
    from backend.app.core.research_security import bounded_json
    data = await bounded_json(request, ProfileLogin, 256)
    directory = profile_root() / hashlib.sha256(data.key.encode()).hexdigest()
    if directory.is_symlink() or not directory.is_dir():
        raise HTTPException(401, "Unknown profile.")
    return {"token":guests.start(directory)}


def checked_input(sample):
    filename, expected = SAMPLES[sample]
    path = settings.demo_samples_dir / filename
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 12*1024*1024:
        raise HTTPException(503, "Example unavailable.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise HTTPException(503, "Example integrity check failed.")
    return path, raw


def run(sample, clinical=None):
    path, raw = checked_input(sample)
    case = clinical.draft["case"]["case_id"] if clinical else "SYN-" + sample.upper()
    if sample == "mri":
        if not research._ANALYSIS_LOCK.acquire(blocking=False):
            raise HTTPException(429, "Another assessment is running.")
        try:
            cp, allowed = mri.registry()
            storage = mri.root()
            mri.quota(storage)
            with TemporaryDirectory(dir=storage) as tmp:
                source = Path(tmp)/"input.nii.gz"
                source.write_bytes(raw)
                return mri.assess(source, Path(tmp), case, cp, allowed, "compatible_research")
        finally:
            research._ANALYSIS_LOCK.release()
    image = base64.b64encode(raw).decode("ascii")
    if sample.startswith("slice-"):
        return brain_classifier.assess(SliceRequest(data_mode="synthetic", case_id=case,
            image_base64=image, input_mode="approved_held_out", declare_known_tumor_t1ce=True))
    vlm = None
    if sample == "breast-a":
        bundle = (path.parent/"vlm.json").read_bytes()
        if hashlib.sha256(bundle).hexdigest() != "19c9ca90a1c88d44fcd35d190a37fb4aac90a317367ad24fe8d5b9e8e88c8c43":
            raise HTTPException(503, "Example observations unavailable.")
        vlm = json.loads(bundle)
    return research.assess(AssessmentRequest(data_mode="synthetic", case_id=case,
        modality="breast_histopathology", image_base64=image, vlm_bundle=vlm, clinical=clinical))


@router.post("/examples/{sample}", status_code=201, dependencies=[Depends(require_token)])
async def assess_example(sample: str):
    if not settings.demo_samples_dir or sample not in SAMPLES:
        raise HTTPException(404, "Unknown example.")
    return await call(run, sample)


@router.delete("/guest", dependencies=[Depends(require_token)], status_code=204)
async def end_visit():
    visit = guests.current.get()
    if visit is None:
        raise HTTPException(403, "Visitor session required.")
    with guests.lock:
        visit.last = 0
        visit.ended = True
        for key, item in list(guests.visits.items()):
            if item is visit:
                del guests.visits[key]

from functools import lru_cache
from io import BytesIO
from fastapi import Response


@lru_cache(maxsize=9)
def thumbnail(sample, directory, channel=0):
    from PIL import Image
    path, raw = checked_input(sample)
    if sample == "mri":
        import nibabel as nib
        import numpy as np
        plane = np.rot90(np.asarray(nib.load(path).dataobj[:, :, 87, channel], dtype=float))
        image = Image.fromarray(np.clip(plane * 255 / max(1, np.percentile(plane, 99.8)), 0, 255).astype("uint8"))
    else:
        image = Image.open(BytesIO(raw)).convert("RGB")
    image.thumbnail((360, 260))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


@router.get("/examples/{sample}/preview", dependencies=[Depends(require_token)])
async def preview(sample:str):
    if settings.demo_samples_dir and sample in ("mri-t1", "mri-t1ce", "mri-t2"):
        channel = ("mri","mri-t1","mri-t1ce","mri-t2").index(sample)
        return Response(await call(thumbnail,"mri",settings.demo_samples_dir,channel),media_type="image/png")
    if not settings.demo_samples_dir or sample not in SAMPLES:
        raise HTTPException(404, "Unknown example.")
    return Response(await call(thumbnail, sample, settings.demo_samples_dir),media_type="image/png")


def guided_queue():
    from backend.app.core.config import ROOT
    from backend.app.schemas.research import ReviewQueueRequest
    if not settings.demo_samples_dir:
        raise HTTPException(404, "Examples disabled.")
    raw = (settings.demo_samples_dir / "01-Breast-Full/llm_proposals.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "1642f8da4e0f49585f9cfcbc31041a5003b4c86584b73098abb070b862adb8d5":
        raise HTTPException(503, "Original proposals unavailable.")
    case = CaseInput.model_validate_json((ROOT/"frontend/src/syntheticCase.json").read_bytes())
    draft = research.intake(case)["draft"]
    queue = research.make_queue(ReviewQueueRequest(draft=draft, source_proposals=json.loads(raw)))
    return draft, queue


@router.get("/guided", dependencies=[Depends(require_token)])
async def guided():
    _, data = await call(guided_queue)
    return {"draft":data["draft"], "review_queue":data["review_queue"]}


class CustomIntake(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case: CaseInput
    fictional: bool = Field(strict=True)


class ReviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    review: dict
    custom: CustomIntake | None = None
    sample: str = Field(default="breast-a", pattern="^breast-[ab]$")


@router.post("/guided/{action}", dependencies=[Depends(require_token)])
async def submit_review(action:str, request:Request):
    from backend.app.core.research_security import bounded_json
    from backend.app.schemas.research import ClinicalRequest
    if action == "prepare":
        custom = await bounded_json(request, CustomIntake, 32768)
        if not custom.fictional or custom.case.modality != "breast_histopathology":
            raise HTTPException(422, "Use fictional breast cases only.")
        data = await call(research.intake, custom.case)
        from backend.app.services.note_assistant import assistance
        data["assistant"] = await call(assistance, data["draft"])
        return data
    if action not in ("preview","run"):
        raise HTTPException(404,"Unknown review action.")
    body = await bounded_json(request, ReviewInput, 32768)
    if body.custom:
        case = body.custom.case
        if not body.custom.fictional or case.modality != "breast_histopathology" or case.case_id != "SYN-"+body.sample.upper():
            raise HTTPException(422, "Review must match the selected fictional sample.")
        draft = (await call(research.intake, case))["draft"]
        clinical = ClinicalRequest(draft=draft, review=body.review)
    else:
        original, queue = await call(guided_queue)
        clinical = ClinicalRequest(draft=queue["draft"], original_draft=original,
                                   proposals=queue["review_proposals"], review=body.review)
    if body.review.get("reviewed_context") is not True:
        raise HTTPException(422,"Explicit review required.")
    result = await call(research.review_context, clinical)
    if action == "preview":
        return {**result,"rag":(await call(research.evidence,clinical))["rag"]}
    return await call(run,body.sample,clinical)

@router.post("/context/check", dependencies=[Depends(require_token)])
async def check_context(request:Request):
    from backend.app.core.research_security import bounded_json
    from ml.clinical.neurology import NeuroContext
    await bounded_json(request, NeuroContext, 32768)
    return {"valid":True}
