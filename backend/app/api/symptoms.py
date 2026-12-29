"""Optional persistence for fictional questionnaires only. Personal mode stays in browser memory."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import Field, StrictBool
from backend.app.api.research import call
from backend.app.core import guests
from backend.app.core.config import ROOT
from backend.app.core.research_security import bounded_json, require_token
from backend.app.schemas.research import StrictRequest
from backend.app.services import research, report_db
from backend.app.services.report_identity import identity

BASE = "/api/v1/symptoms/assessments"
router = APIRouter(prefix=BASE, dependencies=[Depends(require_token)])
guide = json.loads((ROOT/"frontend/src/guidance.json").read_bytes())


class FictionalAnswers(StrictRequest):
    fictional: StrictBool
    topic: Literal["neuro", "breast"]
    selected: list[str] = Field(min_length=1, max_length=12)
    duration: Literal["today", "days", "weeks", "unknown"]
    course: Literal["worse", "same", "better", "recurring", "unknown"]


def root():
    p = guests.storage(research.storage_root() / "symptoms", "symptoms")
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    return p


def save(body):
    questions = guide["questions"]
    selected = set(body.selected)
    if not body.fictional or len(selected) != len(body.selected) or not selected.issubset(questions):
        raise HTTPException(422, "Invalid selections.")
    for key in selected:
        row = questions[key]
        if row[0] != body.topic or (len(row)>5 and row[5] not in selected):
            raise HTTPException(422, "Inconsistent selections.")
    priority = ["emergency","urgent","appointment"]
    ordered = sorted(body.selected,key=lambda key:priority.index(questions[key][3]))
    aid = uuid4().hex
    report = {**identity(aid,"SYMPTOMS"),"status":"educational_guidance",
              "research_case_id":"SYN-"+body.topic.upper()+"-"+aid[:6].upper(),
              "schema_version":"symptoms-v1","answers":body.model_dump(),
              "guidance_version":guide["version"],"data_mode":"synthetic",
              "guidance":[{"label":questions[k][1],"level":questions[k][3],"text":questions[k][4],
                           "source":guide["sources"][questions[k][2]]} for k in ordered],
              "warning":"Educational examples only. No diagnosis, cancer screening or clinical clearance."}
    with research._STORE_LOCK:
        storage = root()
        if len(research._saved(storage))>=research.MAX_REPORTS:
            raise HTTPException(507, "Report limit reached.")
        with TemporaryDirectory(dir=storage) as tmp:
            output = Path(tmp)/"result"
            output.mkdir()
            (output/"assessment.json").write_text(json.dumps(report),encoding="utf8")
            report_db.publish(output,storage/aid,"SYMPTOMS")
    return report


@router.post("",status_code=201)
async def create(request:Request):
    return await call(save, await bounded_json(request,FictionalAnswers,2048))


@router.get("")
def listing(q:str=""):
    with research._STORE_LOCK:
        return report_db.history(root(),"SYMPTOMS",BASE,q)


@router.get("/{aid}")
def reopen(aid:str):
    with research._STORE_LOCK:
        return report_db.load(research._directory(root(),aid),"SYMPTOMS")


@router.delete("/{aid}",status_code=204)
def remove(aid:str):
    with research._STORE_LOCK:
        report_db.delete(research._directory(root(),aid))
    return Response(status_code=204)
