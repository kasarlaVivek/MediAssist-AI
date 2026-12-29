"""Phase 6 API: local bearer-protected research workflow, no diagnosis."""
from fastapi import APIRouter,Depends,HTTPException,Request,Response
from starlette.concurrency import run_in_threadpool
from ml.clinical.schemas import CaseInput
from backend.app.core.research_security import bounded_json,require_token
from backend.app.schemas.research import AssessmentRequest,ClinicalRequest,ReviewQueueRequest,MAX_BODY
from backend.app.services import research as service

router=APIRouter(prefix="/api/v1",tags=["phase6-research"],dependencies=[Depends(require_token)])

def body_schema(model):
    # Resolve Pydantic's local $defs before inserting into the OpenAPI
    # document; otherwise nested "#/$defs" references point to its root.
    schema=model.model_json_schema()
    defs=schema.pop("$defs",{})
    def inline(value):
        if isinstance(value,list):
            return [inline(x) for x in value]
        if isinstance(value,dict):
            if "$ref" in value and value["$ref"].startswith("#/$defs/"):
                return {**inline(defs[value["$ref"].split("/")[-1]]),
                        **{k:inline(v) for k,v in value.items() if k!="$ref"}}
            return {k:inline(v) for k,v in value.items()}
        return value
    return {"requestBody":{"required":True,"content":{"application/json":{"schema":inline(schema)}}}}

async def call(fn,*args):
    try:return await run_in_threadpool(fn,*args)
    except HTTPException:raise
    except (ValueError,TypeError,KeyError,AttributeError,RecursionError):
        raise HTTPException(422,"Artifact or clinical data validation failed.") from None
    except Exception:
        # Do not expose raw paths, notes, model tracebacks or exception text.
        raise HTTPException(500,"Local research operation failed.") from None

@router.get("/models")
async def models():
    return await call(service.availability)

@router.post("/clinical/intake",openapi_extra=body_schema(CaseInput))
async def intake(request:Request):
    return await call(service.assisted_intake,await bounded_json(request,CaseInput))

@router.post("/clinical/review-queue",openapi_extra=body_schema(ReviewQueueRequest))
async def review_queue(request:Request):
    return await call(service.make_queue,await bounded_json(request,ReviewQueueRequest))

@router.post("/clinical/review",openapi_extra=body_schema(ClinicalRequest))
async def review(request:Request):
    return await call(service.review_context,await bounded_json(request,ClinicalRequest))

@router.post("/evidence",openapi_extra=body_schema(ClinicalRequest))
async def evidence(request:Request):
    return await call(service.evidence,await bounded_json(request,ClinicalRequest))

@router.post("/assessments",status_code=201,openapi_extra=body_schema(AssessmentRequest))
async def assess(request:Request):
    return await call(service.assess,await bounded_json(request,AssessmentRequest,MAX_BODY))

@router.get("/assessments")
async def list_assessments(q:str=""):
    return await call(service.list_reports,q)

@router.get("/assessments/{assessment_id}")
async def report(assessment_id:str):
    return await call(service.get_report,assessment_id)

@router.get("/assessments/{assessment_id}/artifacts/{kind}")
async def artifact(assessment_id:str,kind:str):
    data,media=await call(service.get_artifact,assessment_id,kind)
    return Response(content=data,media_type=media,headers={"X-Content-Type-Options":"nosniff"})

@router.delete("/assessments/{assessment_id}",status_code=204)
async def delete(assessment_id:str):
    await call(service.delete_report,assessment_id)
    return Response(status_code=204)
