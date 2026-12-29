"""Idempotent SQLite import for the configured local research report folders."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.services import brain_classifier, mri, report_db, research


def main():
    failures = 0
    for label, get_root, history in (
        ("Breast", research.storage_root, research.list_reports),
        ("MRI", mri.root, mri.list_reports),
        ("Brain classifier", brain_classifier.root, brain_classifier.listing),
    ):
        items = history()["assessments"]
        unavailable = sum(row["status"] == "stored_report_unavailable" for row in items)
        with report_db.transaction(get_root()) as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchone():
                raise RuntimeError(f"{label} database integrity check failed")
            count = db.execute("SELECT count(*) FROM assessments").fetchone()[0]
        print(f"{label}: {count} database rows, {unavailable} unavailable, integrity OK")
        failures += unavailable
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
