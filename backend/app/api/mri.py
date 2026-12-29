"""Authenticated, bounded binary MRI upload API; never accepts client paths."""
from typing import Annotated, Literal
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import APIRouter, Depends, HTTPException, Request, Response, Query
from backend.app.core.research_security import require_token, bounded_json
from backend.app.api.research import call, body_schema
from backend.app.services import mri, research, neurology, neurological_evidence, mri_visualization
from ml.clinical.neurology import NeuroContext, ClearContext
from ml.clinical.schemas import CaseID

router=APIRouter(prefix="/api/v1/mri",tags=["phase8.6-mri"],dependencies=[Depends(require_token)])

@router.get("/models")
async def models():return await call(mri.availability)

@router.post("/assessments",status_code=201)
async def assess(request:Request,case_id:Annotated[CaseID,Query()],data_mode:Literal["synthetic"],declare_msd_input:Literal["yes"],input_mode:Literal["approved_held_out","compatible_research"]="approved_held_out",declare_compatible_input:Literal["yes"]|None=None):
    if input_mode=="compatible_research" and declare_compatible_input!="yes":
        raise HTTPException(422,"Explicit compatible research input declaration required.")
    if request.headers.get("content-type","").split(";")[0].lower()!="application/octet-stream":
        raise HTTPException(415,"Send an original .nii.gz file as application/octet-stream.")
    if request.headers.get("content-encoding","identity").lower()!="identity":
        raise HTTPException(415,"HTTP compression is not supported.")
    length=request.headers.get("content-length")
    if length is not None:
        try:n=int(length)
        except ValueError:raise HTTPException(400,"Invalid Content-Length.") from None
        if n<=0:raise HTTPException(400,"Empty upload.")
        if n>mri.MAX_UPLOAD:raise HTTPException(413,"MRI upload exceeds limit.")
    if not research._ANALYSIS_LOCK.acquire(blocking=False):
        raise HTTPException(429,"Another assessment is running.")
    try:
        try:cp,allowed=await call(mri.registry)
        except HTTPException:raise HTTPException(503,"Approved MRI checkpoint, manifest or evaluation unavailable.") from None
        storage=mri.root()
        mri.quota(storage)
        with TemporaryDirectory(prefix=".phase85-",dir=storage) as stage:
            work=Path(stage);input_path=work/"input.nii.gz";total=0
            with input_path.open("xb") as f:
                async for part in request.stream():
                    total+=len(part)
                    if total>mri.MAX_UPLOAD:raise HTTPException(413,"MRI upload exceeds limit.")
                    f.write(part)
            if not total:raise HTTPException(400,"Empty upload.")
            return await call(mri.assess,input_path,work,case_id,cp,allowed,input_mode)
    finally:
        research._ANALYSIS_LOCK.release()

@router.get("/assessments")
async def listing(q:str=""):return await call(mri.list_reports,q)

@router.get("/assessments/{aid}")
async def report(aid:str):return await call(mri.get_report,aid)

@router.get("/assessments/{aid}/artifacts/{kind}")
async def artifact(aid:str,kind:str):
    data,media=await call(mri.get_artifact,aid,kind)
    headers={"X-Content-Type-Options":"nosniff"}
    if kind=="segmentation-mask":headers["Content-Disposition"]='attachment; filename="prediction.nii.gz"'
    return Response(content=data,media_type=media,headers=headers)

@router.delete("/assessments/{aid}",status_code=204)
async def delete(aid:str):
    await call(mri.delete_report,aid)
    return Response(status_code=204)

@router.post("/assessments/{aid}/neurological-context",openapi_extra=body_schema(NeuroContext))
async def neurological_context(aid:str,request:Request):
    return await call(neurology.save,aid,await bounded_json(request,NeuroContext,32768))

@router.post("/assessments/{aid}/neurological-context/clear",openapi_extra=body_schema(ClearContext))
async def neurological_context_clear(aid:str,request:Request):
    return await call(neurology.clear,aid,await bounded_json(request,ClearContext,1024))

@router.post("/assessments/{aid}/neurological-evidence",openapi_extra=body_schema(ClearContext))
async def neurological_rag(aid:str,request:Request):
    return await call(neurological_evidence.retrieve,aid,await bounded_json(request,ClearContext,1024))

@router.get("/assessments/{aid}/visualization/{plane}/{index}")
async def slice_image(aid:str,plane:Literal["axial","coronal","sagittal"],index:int):
    data=await call(mri_visualization.get_slice,aid,plane,index)
    return Response(content=data,media_type="image/png",headers={"X-Content-Type-Options":"nosniff"})

@router.post("/assessments/{aid}/visualization-source")
async def visualization_source(aid:str,request:Request,data_mode:Literal["synthetic"],declare_msd_input:Literal["yes"]):
    if request.headers.get("content-type","").split(";")[0].lower()!="application/octet-stream":
        raise HTTPException(415,"Send the exact original MRI as application/octet-stream.")
    if request.headers.get("content-encoding","identity").lower()!="identity":
        raise HTTPException(415,"HTTP compression is not supported.")
    length=request.headers.get("content-length")
    if length is not None:
        try:n=int(length)
        except ValueError:raise HTTPException(400,"Invalid Content-Length.") from None
        if n<=0:raise HTTPException(400,"Empty upload.")
        if n>mri.MAX_UPLOAD:raise HTTPException(413,"MRI upload exceeds limit.")
    if not research._ANALYSIS_LOCK.acquire(blocking=False):
        raise HTTPException(429,"Another assessment is running.")
    try:
        # Reject invalid report ID before writing a temporary upload.
        research._directory(mri.root(),aid)
        with TemporaryDirectory(prefix=".phase94-",dir=mri.root()) as stage:
            source=Path(stage)/"source.nii.gz";total=0
            with source.open("xb") as f:
                async for part in request.stream():
                    total+=len(part)
                    if total>mri.MAX_UPLOAD:raise HTTPException(413,"MRI upload exceeds limit.")
                    f.write(part)
            if not total:raise HTTPException(400,"Empty upload.")
            return await call(mri_visualization.attach_source,aid,source)
    finally:
        research._ANALYSIS_LOCK.release()
