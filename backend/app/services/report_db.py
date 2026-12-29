"""SQLite report storage. Callers serialize mutations with the shared store lock."""
from contextlib import closing, contextmanager
import json
import os
import shutil
import sqlite3
from uuid import uuid4

from fastapi import HTTPException
from backend.app.services.report_identity import identity, storage_timestamp

DATABASE = "reports.sqlite3"
SCHEMA = """
CREATE TABLE assessments (
    assessment_id TEXT PRIMARY KEY,
    report_id TEXT UNIQUE NOT NULL,
    workflow TEXT NOT NULL,
    case_id TEXT NOT NULL,
    status TEXT NOT NULL,
    saved_at TEXT NOT NULL,
    source_version TEXT,
    report_json TEXT NOT NULL
);
CREATE INDEX history_time ON assessments(saved_at DESC, assessment_id);
CREATE INDEX history_case ON assessments(case_id COLLATE NOCASE);
CREATE TABLE predictions (
    assessment_id TEXT REFERENCES assessments ON DELETE CASCADE,
    label TEXT NOT NULL,
    score REAL NOT NULL,
    PRIMARY KEY (assessment_id, label)
);
CREATE TABLE clinical_context (
    assessment_id TEXT PRIMARY KEY REFERENCES assessments ON DELETE CASCADE,
    revision TEXT,
    context_json TEXT NOT NULL
);
CREATE TABLE medical_evidence (
    assessment_id TEXT PRIMARY KEY REFERENCES assessments ON DELETE CASCADE,
    evidence_json TEXT NOT NULL
);
PRAGMA user_version=1;
"""


@contextmanager
def transaction(root):
    path = root / DATABASE
    if any((root / (DATABASE + suffix)).is_symlink() for suffix in ("", "-journal", "-wal", "-shm")):
        raise HTTPException(503, "Unsafe database path.")
    try:
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.executescript("BEGIN IMMEDIATE;"+SCHEMA+"COMMIT;")
            elif version != 1:
                raise HTTPException(503, "Unsupported report database version.")
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
    except sqlite3.Error:
        raise HTTPException(503, "Report database unavailable.") from None


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _details(db, aid, report):
    context = report.get("clinical_context") or report.get("clinical_analysis")
    evidence = report.get("medical_evidence")
    db.execute("DELETE FROM clinical_context WHERE assessment_id=?", (aid,))
    db.execute("DELETE FROM medical_evidence WHERE assessment_id=?", (aid,))
    if context and context.get("status") not in ("not_entered", "not_supplied", "stored_context_invalid"):
        db.execute("INSERT INTO clinical_context VALUES (?,?,?)",
                   (aid, report.get("neurological_revision"), _encode(context)))
    if evidence and (report.get("clinical_analysis") or evidence.get("evidence_sha256")):
        if evidence.get("status") != "not_run":
            db.execute("INSERT INTO medical_evidence VALUES (?,?)", (aid, _encode(evidence)))


def _version(folder):
    source = folder / "assessment.json"
    if source.is_symlink():
        return "unsafe"
    try:
        info = source.stat()
    except FileNotFoundError:
        return None
    return f"{info.st_mtime_ns}:{info.st_size}:{info.st_ino}"


def _insert(db, folder, kind, *, legacy=True):
    from backend.app.services import research
    aid = folder.name
    info = identity(aid, kind)
    report = json.loads(research._safe_read(folder, folder/"assessment.json"))
    if not all(isinstance(report[k], str) for k in ("research_case_id", "status")):
        raise ValueError("Invalid report metadata")
    classifier = report.get("image_analysis", report).get("classifier") or {}
    scores = [(aid, label, float(value)) for label, value in (classifier.get("model_scores") or {}).items()]
    db.execute("INSERT INTO assessments VALUES (?,?,?,?,?,?,?,?)",
               (aid, info["report_id"], info["report_workflow"], report["research_case_id"],
                report["status"], storage_timestamp(folder), _version(folder) if legacy else None, _encode(report)))
    db.executemany("INSERT INTO predictions VALUES (?,?,?)", scores)
    if kind in ("BRAIN","BRAINCLASS"):
        from backend.app.services import neurology
        report = neurology.attach(folder, report)
    _details(db, aid, report)


def publish(output, folder, kind):
    """Commit the model output and SQL rows together or undo the move."""
    moved = False
    try:
        with transaction(folder.parent) as db:
            os.replace(output, folder)
            moved = True
            _insert(db, folder, kind, legacy=False)
    except Exception:
        if moved:
            os.replace(folder, output)
        raise


def load(folder, kind):
    with transaction(folder.parent) as db:
        row = db.execute("SELECT source_version, report_json FROM assessments WHERE assessment_id=?",
                         (folder.name,)).fetchone()
        if row is not None:
            version = _version(folder) if row["source_version"] else None
            if version is None or version == row["source_version"]:
                return json.loads(row["report_json"])
            db.execute("DELETE FROM assessments WHERE assessment_id=?", (folder.name,))
        _insert(db, folder, kind)
        return json.loads(db.execute("SELECT report_json FROM assessments WHERE assessment_id=?",
                                     (folder.name,)).fetchone()[0])


def history(root, kind, base, query=""):
    """Backfill pre-SQLite folders once. Never reparse indexed report JSON."""
    from backend.app.services import research
    with transaction(root) as db:
        known = dict(db.execute("SELECT assessment_id, source_version FROM assessments"))
        folders = {p.name: p for p in research._saved(root)}
        items = []
        unavailable = set()
        for aid, folder in folders.items():
            if aid in known and (not known[aid] or _version(folder) in (None, known[aid])):
                continue
            db.execute("SAVEPOINT legacy")
            try:
                db.execute("DELETE FROM assessments WHERE assessment_id=?", (aid,))
                _insert(db, folder, kind)
            except (HTTPException, ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError, RecursionError):
                db.execute("ROLLBACK TO legacy")
                unavailable.add(aid)
                info = identity(aid, kind)
                if query.strip().lower() in info["report_id"].lower():
                    items.append({**info, "saved_at": storage_timestamp(folder), "status": "stored_report_unavailable"})
            db.execute("RELEASE legacy")
        rows = db.execute("""
            SELECT assessment_id, report_id, workflow AS report_workflow,
                   case_id AS research_case_id, status, saved_at
            FROM assessments
            WHERE instr(lower(case_id),lower(?1)) OR instr(lower(report_id),lower(?1))
            ORDER BY saved_at DESC, assessment_id
        """, (query.strip(),))
        for row in rows:
            if row["assessment_id"] in folders and row["assessment_id"] not in unavailable:
                items.append({**row, "report_url": base + "/" + row["assessment_id"]})
        return {"assessments": items, "count": len(items)}


def delete(folder):
    staged = folder.with_name(".deleting-" + uuid4().hex)
    moved = False
    try:
        with transaction(folder.parent) as db:
            db.execute("DELETE FROM assessments WHERE assessment_id=?", (folder.name,))
            os.replace(folder, staged)
            moved = True
    except Exception:
        if moved:
            os.replace(staged, folder)
        raise
    shutil.rmtree(staged)


@contextmanager
def edit_details(folder, base):
    """Keep validated neurological projections and revision files in sync."""
    from backend.app.services import neurology, neurological_evidence, research
    previous = {}
    for module in (neurology, neurological_evidence):
        path = folder / module.FILE
        if path.is_symlink():
            raise HTTPException(409, "Unsafe report detail path.")
        previous[path] = research._safe_read(folder, path, module.LIMIT) if path.exists() else None
    try:
        with transaction(folder.parent) as db:
            yield
            _details(db, folder.name, neurology.attach(folder, base))
    except Exception:
        for path, raw in previous.items():
            if raw is None:
                path.unlink(missing_ok=True)
            elif not path.exists() or path.read_bytes() != raw:
                path.write_bytes(raw)
        raise
