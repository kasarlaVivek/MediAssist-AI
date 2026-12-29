from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.examples import router as examples_router
from backend.app.api.symptoms import router as symptoms_router
from backend.app.api.health import router
from backend.app.api.research import router as research_router
from backend.app.api.mri import router as mri_router
from backend.app.api.brain_classifier import router as brain_classifier_router
from backend.app.core.config import settings

app = FastAPI(title=settings.app_name, version="0.10.0",
              openapi_url=None if settings.app_env == "hosted" else "/openapi.json")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_methods=["GET","POST","DELETE","OPTIONS"],
    allow_headers=["*"],
)
app.include_router(router)
app.include_router(symptoms_router)
app.include_router(examples_router)


@app.middleware("http")
async def private_research_responses(request,call_next):
    response=await call_next(request)
    if request.url.path.startswith("/api/v1/"):
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
    return response

app.include_router(research_router)
app.include_router(mri_router)

app.include_router(brain_classifier_router)
