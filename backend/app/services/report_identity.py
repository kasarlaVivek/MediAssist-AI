"""Stable display IDs derived from the existing immutable storage UUID.
No counter, migration, timestamp guess, or rewrite of protected source reports.
"""
import re

def identity(aid,kind):
    if not re.fullmatch(r"[0-9a-f]{32}",aid) or kind not in ("BRAIN","BREAST","BRAINCLASS","SYMPTOMS"):
        raise ValueError("Invalid report identity.")
    return {"assessment_id":aid,"report_id":f"MA-{kind}-{aid.upper()}",
            "report_workflow":{"BRAIN":"brain_mri","BREAST":"breast_research","BRAINCLASS":"brain_classifier","SYMPTOMS":"symptoms"}[kind]}

def storage_timestamp(path):
    """Filesystem base-report modification time, not study acquisition date."""
    from datetime import datetime,timezone
    try:
        target=path/"assessment.json"
        if target.is_symlink() or not target.is_file():return None
        return datetime.fromtimestamp(target.stat().st_mtime,timezone.utc).isoformat()
    except OSError:return None
