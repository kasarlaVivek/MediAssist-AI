"""Review fixed held-out true/false positives and negatives without retraining."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from ml.classification.common import ROOT, manifest_fingerprints, read_json
from ml.classification.model import write_json
from ml.explainability.service import ExplanationService, LABELS, POLICY

CATEGORIES = {"true_negative": (0,0), "false_positive": (0,1), "false_negative": (1,0), "true_positive": (1,1)}


def compare(root, manifests, run, output, per_category=1, policy=POLICY):
    root, run, output = Path(root).resolve(), Path(run), Path(output)
    if not 1 <= per_category <= 10:
        raise ValueError("per-category must be in [1,10].")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    frames, fingerprints = manifest_fingerprints(manifests)
    service = ExplanationService(run/"best.pt", policy)
    info = read_json(run/"run.json")
    report = read_json(run/"evaluation/metrics.json")
    if info["status"] != "completed" or info["best_epoch"] != service.checkpoint["epoch"] or report["checkpoint_epoch"] != info["best_epoch"]:
        raise ValueError("Checkpoint does not match completed evaluation.")
    if any(x != fingerprints for x in (service.checkpoint["manifest_fingerprints"], info["manifest_fingerprints"], report["manifest_fingerprints"])):
        raise ValueError("Manifest fingerprints changed since held-out evaluation.")
    prior = pd.read_csv(run/"evaluation/test_predictions.csv")
    test = frames["test"]
    if prior.path.duplicated().any() or set(prior.path) != set(test.path):
        raise ValueError("Evaluation prediction paths do not match held-out manifest.")
    joined = test.merge(prior[["path","patient_group","label","predicted_label","malignant_score"]],
                        on="path", suffixes=("", "_evaluated"), validate="one_to_one")
    if not (joined.label == joined.label_evaluated).all() or not (joined.patient_group == joined.patient_group_evaluated).all():
        raise ValueError("Evaluation labels/groups differ from manifest.")
    scores = joined.malignant_score.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or not ((scores>=0)&(scores<=1)).all() or not np.array_equal(joined.predicted_label.to_numpy(), (scores>0.5).astype(int)):
        raise ValueError("Invalid stored prediction scores/classes.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".compare-", dir=output.parent) as temp:
        stage=Path(temp)/"result"
        stage.mkdir()
        cases, available = [], {}
        for category,(truth,predicted) in CATEGORIES.items():
            subset = joined[(joined.label==truth)&(joined.predicted_label==predicted)].sort_values("path")
            available[category] = len(subset)
            if subset.empty:
                continue
            selected = subset.sample(n=min(len(subset),per_category),random_state=service.policy["comparison_seed"])
            for i,row in enumerate(selected.itertuples(),1):
                path = (root/row.path).resolve()
                if not path.is_relative_to(root) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row.sha256:
                    raise ValueError(f"Missing, changed or unsafe held-out file: {row.path}")
                folder=f"{category}/{i:02d}"
                metadata=service.explain(path,stage/folder,service.policy["supported_modality"],ground_truth=LABELS[truth])
                live=LABELS.index(metadata["experimental_prediction"])
                cases.append({"evaluation_category":category,"current_category":next(k for k,v in CATEGORIES.items() if v==(truth,live)),
                              "source_path":row.path,"source_label":LABELS[truth],"prior_predicted_class":LABELS[predicted],
                              "current_predicted_class":LABELS[live],"prior_malignant_score":float(row.malignant_score),
                              "current_malignant_score":metadata["model_scores"]["malignant"],
                              "prediction_agrees":bool(live==predicted),"heatmap_status":metadata["heatmap_status"],
                              "review_status":metadata["uncertainty"]["status"],"comparison_image":folder+"/comparison.png"})
        summary={"purpose":"Qualitative held-out review only; do not tune on this cohort.",
                 "checkpoint_epoch":service.checkpoint["epoch"],"checkpoint_sha256":service.checkpoint_sha256,
                 "manifest_fingerprints":fingerprints,"available_categories":available,
                 "cases_per_category_requested":per_category,"selection_seed":service.policy["comparison_seed"],
                 "cases":cases,"warning":"Source groups inferred, no verified tumor masks. Hardware differences may affect predictions; both prior and current classes are recorded."}
        write_json(summary,stage/"summary.json")
        pd.DataFrame(cases).to_csv(stage/"summary.csv",index=False)
        stage.rename(output)
    print(json.dumps(summary,indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"data/raw/breakhis")
    p.add_argument("--manifests",type=Path,default=ROOT/"data/manifests/breakhis-v1")
    p.add_argument("--run",type=Path,default=ROOT/"artifacts/models/phase2/run-01")
    p.add_argument("--output",type=Path,default=ROOT/"artifacts/reports/phase3/test_review")
    p.add_argument("--per-category",type=int,default=1)
    p.add_argument("--policy",type=Path,default=POLICY)
    args=p.parse_args()
    torch.set_num_threads(4)
    compare(args.root,args.manifests,args.run,args.output,args.per_category,args.policy)


if __name__=="__main__":
    main()
