# Phase 10.5 | SQLite report storage

The FastAPI service uses Python's sqlite3 module. No database server, account or
extra dependency is required. Each workflow owns a separate reports.sqlite3 in
its configured report directory. Default directories are storage/results/phase6
for breast, phase85 for MRI and phase95 for brain classification.

## Schema

```mermaid
erDiagram
    assessments ||--o{ predictions : has
    assessments ||--o| clinical_context : has
    assessments ||--o| medical_evidence : has
    assessments {
        text assessment_id PK
        text report_id UK
        text workflow
        text case_id
        text status
        text saved_at
        text source_version
        text report_json
    }
    predictions {
        text assessment_id PK,FK
        text label PK
        real score
    }
    clinical_context {
        text assessment_id PK,FK
        text revision
        text context_json
    }
    medical_evidence {
        text assessment_id PK,FK
        text evidence_json
    }
```

An assessment ID identifies one inference run. Case IDs can repeat. MRI voxel
measurements remain in the base report. Only classifier scores populate
predictions. SQLite stores the immutable base report and indexed history.
Neurological context and evidence tables reflect validated sidecar changes.
The existing revision files are still used for provenance checks on reopen.
Editing a confirmed context invalidates its dependent evidence.

## Use and migration

Save, reopen, edit context, export and delete through the existing dashboard.
History combines the three workflow lists and filters the displayed rows locally.
API clients can use an optional q parameter on each authenticated assessments
collection to search by literal case or report ID substring, ignoring ASCII case.

History imports existing assessment folders on first access. Legacy files whose
modification time, size or file identity changes are reimported. New reports use
the SQL base record after creation. To import all three stores explicitly and
check database integrity, stop concurrent writers and run from the repository root.

```powershell
.\.venv\Scripts\python.exe scripts/migrate_reports.py
```

The college launcher uses isolated storage under artifacts/reports/college-sessions
with a fresh directory per launch. Previous demo sessions stay separate from the
local databases. Export any reports needed for presentation before stopping.

## Operations

Run one worker. Back up the entire workflow directory while the service is stopped.
Include SQLite, UUID folders, JSON, masks, overlays and viewer cache. A database
alone cannot restore those artifacts. Keep all copies private. SQLite files are
unencrypted. Do not store patient records. Use the app to delete reports so SQL
foreign keys cascade and the associated folder is removed. Existing artifact
quotas exclude the additional SQLite files.

A transaction rolls back a failed SQL operation. File moves and context updates
have compensating cleanup for ordinary errors. A power loss between a filesystem
operation and SQL commit may require recovery from backup. Review any leftover
.deleting-* directories before manual cleanup. Do not edit live databases.
