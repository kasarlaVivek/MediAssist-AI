"""Bounded JSON and explicit local operator authorization."""
import hmac
import json
import math
from fastapi import HTTPException,Request,Depends
from fastapi.security import HTTPBearer,HTTPAuthorizationCredentials
from pydantic import ValidationError
from backend.app.core.config import settings
from backend.app.schemas.research import MAX_JSON_BODY
from ml.rag.core import no_duplicates

bearer=HTTPBearer(auto_error=False,scheme_name="LocalOperatorToken")

async def require_token(request: Request, credentials:HTTPAuthorizationCredentials|None=Depends(bearer)):
    from backend.app.core import guests
    if settings.demo_samples_dir and credentials and credentials.credentials.startswith("guest-"):
        visit = guests.acquire(credentials.credentials, request)
        marker = guests.current.set(visit)
        try:
            yield
        finally:
            guests.current.reset(marker)
            guests.release(visit)
        return
    if not settings.operator_token_configured:
        raise HTTPException(503,"Phase 6 API disabled; configure a local operator token.")
    token=settings.phase6_api_token.get_secret_value()
    supplied=credentials.credentials if credentials else ""
    if not hmac.compare_digest(supplied.encode("utf-8"),token.encode("utf-8")):
        raise HTTPException(401,"Invalid or missing operator token.",headers={"WWW-Authenticate":"Bearer"})
    yield

async def bounded_json(request:Request,model,limit=MAX_JSON_BODY):
    if request.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
        raise HTTPException(415,"Send application/json.")
    if request.headers.get("content-encoding","identity").lower()!="identity":
        raise HTTPException(415,"Compressed request bodies are not supported.")
    length=request.headers.get("content-length")
    if length is not None:
        try:n=int(length)
        except ValueError:raise HTTPException(400,"Invalid Content-Length.") from None
        if n<0:raise HTTPException(400,"Invalid Content-Length.")
        if n>limit:raise HTTPException(413,"Request exceeds size limit.")
    data=bytearray()
    async for part in request.stream():
        if len(data)+len(part)>limit:
            raise HTTPException(413,"Request exceeds size limit.")
        data.extend(part)
    try:
        def reject_constant(_):
            raise ValueError("Nonfinite number")
        def finite_float(raw):
            val=float(raw)
            if not math.isfinite(val):
                raise ValueError("Nonfinite number")
            return val
        value=json.loads(data,object_pairs_hook=no_duplicates,parse_constant=reject_constant,parse_float=finite_float)
    except (ValueError,UnicodeError,RecursionError):
        raise HTTPException(400,"Invalid JSON.") from None
    try:
        return model.model_validate(value)
    except (ValidationError,ValueError,TypeError,RecursionError):
        # Do not reflect raw input, candidate notes, or invalid objects.
        raise HTTPException(422,"Request schema rejected; inspect the API contract.") from None
