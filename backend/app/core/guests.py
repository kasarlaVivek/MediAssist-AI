"""Short-lived college demo workspaces. Only the launcher opts in."""
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

from fastapi import HTTPException

@dataclass
class Visit:
    directory: TemporaryDirectory = field(default_factory=lambda: TemporaryDirectory(prefix="medi-guest-"))
    last: float = field(default_factory=monotonic)
    profile: Path | None = None
    active: int = 0
    attempts: int = 0
    preparations: int = 0
    ended: bool = False

current = ContextVar("guest", default=None)
visits = {}
lock = Lock()
LIFETIME = 1800


def storage(default, workflow):
    visit = current.get()
    return (visit.profile or Path(visit.directory.name)) / workflow if visit else default


def start(profile=None):
    with lock:
        for key, visit in list(visits.items()):
            if not visit.active and monotonic() - visit.last > LIFETIME:
                visit.directory.cleanup()
                del visits[key]
        if len(visits) >= 16:
            raise HTTPException(429, "All demo sessions are busy. Try again later.")
        key = "guest-" + secrets.token_urlsafe(32)
        visits[key] = Visit(profile=profile)
        return key


def acquire(key, request):
    with lock:
        visit = visits.get(key)
        if not visit or monotonic() - visit.last > LIFETIME:
            raise HTTPException(401, "Demo session expired.")
        route = request.scope["route"].path
        if request.method == "POST":
            if route == "/api/v1/examples/{sample}" or request.url.path == "/api/v1/guided/run":
                if visit.attempts >= 8:
                    raise HTTPException(429, "Demo assessment limit reached.")
                visit.attempts += 1
            elif request.url.path == "/api/v1/guided/prepare":
                if visit.preparations >= 12:
                    raise HTTPException(429, "Sample review limit reached.")
                visit.preparations += 1
            elif route != "/api/v1/symptoms/assessments" and request.url.path not in ("/api/v1/guided/preview", "/api/v1/context/check") and not route.endswith(("/neurological-context", "/neurological-evidence", "/neurological-context/clear")):
                raise HTTPException(403, "Use a built-in example in visitor mode.")
        elif request.method not in ("GET", "DELETE"):
            raise HTTPException(403, "Unsupported demo operation.")
        visit.active += 1
        visit.last = monotonic()
        return visit


def release(visit):
    with lock:
        visit.active -= 1
        if visit.ended and not visit.active:
            visit.directory.cleanup()
        visit.last = monotonic()
