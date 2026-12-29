"""Read-only local synthetic release preflight. Never downloads or runs inference."""
import argparse,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.core.config import settings
from backend.app.services import research,mri,brain_classifier

def inspect():
    roots=[research._admin_path(x) for x in (settings.phase6_storage_dir,settings.phase85_storage_dir,settings.phase95_storage_dir)]
    separate=all(not (a==b or a.is_relative_to(b) or b.is_relative_to(a)) for i,a in enumerate(roots) for b in roots[i+1:])
    token_ok=settings.operator_token_configured
    model=research.availability()
    ready=(model["classifier"]["checkpoint_status"]=="present_not_loaded" and model["phase85_mri"]["checkpoint_status"]=="approved_artifacts_present" and model["phase95_classifier"]["status"]=="research_bundle_verified")
    return {"model_artifact_checks_ready":ready,"release":"10.0","synthetic_only":True,"clinical_validation":False,
            "storage_separate":separate,"operator_token_configured":token_ok,
            "models":model,"note":"Availability checks only; run model-backed acceptance before claiming successful local inference."}
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--require-models",action="store_true");args=parser.parse_args()
    result=inspect()
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(0 if result["storage_separate"] and result["operator_token_configured"] and (not args.require_models or result["model_artifact_checks_ready"]) else 2)
