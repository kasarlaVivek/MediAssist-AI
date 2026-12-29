from typing import Literal
from fastapi import APIRouter,Depends,Request,Response
from pydantic import BaseModel,ConfigDict,Field,field_validator
from backend.app.core.research_security import require_token,bounded_json
from backend.app.api.research import call,body_schema
from backend.app.services import brain_classifier as service
from ml.clinical.schemas import CaseID

router=APIRouter(prefix="/api/v1/brain-classifier",tags=["phase9.5-brain-classifier"],dependencies=[Depends(require_token)])
class SliceRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    data_mode:Literal["synthetic"]
    case_id:CaseID
    input_mode:Literal["approved_held_out","compatible_research"]
    declare_known_tumor_t1ce:Literal[True]
    image_base64:str=Field(min_length=1,max_length=7_000_000)
    @field_validator("declare_known_tumor_t1ce",mode="before")
    @classmethod
    def explicit_true(cls,v):
        if v is not True:raise ValueError("Explicit declaration required.")
        return v

@router.get("/models")
async def models():return await call(service.availability)
@router.get("/assessments")
async def listing(q:str=""):return await call(service.listing,q)
@router.post("/assessments",status_code=201,openapi_extra=body_schema(SliceRequest))
async def assess(request:Request):
    return await call(service.assess,await bounded_json(request,SliceRequest,7_100_000))
@router.get("/assessments/{aid}")
async def report(aid:str):return await call(service.get_report,aid)
@router.get("/assessments/{aid}/artifacts/{kind}")
async def artifact(aid:str,kind:str):
    return Response(content=await call(service.artifact,aid,kind),media_type="image/png")
@router.delete("/assessments/{aid}",status_code=204)
async def delete(aid:str):
    await call(service.delete,aid);return Response(status_code=204)


# Independent fictional context; no image score or segmentation is modified.
from ml.clinical.neurology import NeuroContext, ClearContext
from backend.app.services import neurology, neurological_evidence

@router.post("/assessments/{aid}/neurological-context",openapi_extra=body_schema(NeuroContext))
async def neurological_context(aid:str,request:Request):
    return await call(neurology.save,aid,await bounded_json(request,NeuroContext,32768),"brain_t1ce_2d_slice")

@router.post("/assessments/{aid}/neurological-context/clear",openapi_extra=body_schema(ClearContext))
async def neurological_context_clear(aid:str,request:Request):
    return await call(neurology.clear,aid,await bounded_json(request,ClearContext,1024),"brain_t1ce_2d_slice")

@router.post("/assessments/{aid}/neurological-evidence",openapi_extra=body_schema(ClearContext))
async def neurological_rag(aid:str,request:Request):
    return await call(neurological_evidence.retrieve,aid,await bounded_json(request,ClearContext,1024),"brain_t1ce_2d_slice")
