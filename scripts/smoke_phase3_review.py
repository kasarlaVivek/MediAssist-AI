"""Synthetic-only review smoke test; no real histology or performance claims."""
from argparse import Namespace
from pathlib import Path
import tempfile
import json

import numpy as np
from PIL import Image
import pandas as pd
import torch

from ml.data.prepare import prepare
from ml.classification.common import DATA_CONFIG, manifest_fingerprints, read_json
from ml.classification.model import build_model, atomic_save, write_json
from ml.classification.evaluate import evaluate
from ml.explainability.compare import compare


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        root=temp/"fixture"
        root.mkdir()
        for label,code,subtype in ((0,"B","A"),(1,"M","DC")):
            for i in range(6):
                arr=np.random.default_rng(123+label*100+i).integers(0,256,(260,300,3),dtype=np.uint8)
                Image.fromarray(arr).save(root/f"SOB_{code}_{subtype}-14-{100+label*100+i}-40-001.png")
        manifests=temp/"manifests"
        prepare(root,manifests,dataset_kind="synthetic_test_fixture")
        _,fingerprints=manifest_fingerprints(manifests)
        run=temp/"fixture_run"
        run.mkdir()
        config=read_json(DATA_CONFIG)
        atomic_save({"schema_version":1,"architecture":"efficientnet_b0","class_to_index":config["class_to_index"],
                     "preprocessing":config,"epoch":0,"manifest_fingerprints":fingerprints,
                     "model_state_dict":build_model().state_dict()},run/"best.pt")
        write_json({"status":"completed","best_epoch":0,"manifest_fingerprints":fingerprints},run/"run.json")
        evaluate(Namespace(run=run,root=root,manifests=manifests,data_config=DATA_CONFIG,device="cpu",batch_size=4,num_workers=0))
        summary=compare(root,manifests,run,temp/"review")
        assert sum(summary["available_categories"].values())==2
        assert len(summary["cases"])==2
        assert all(c["prediction_agrees"] for c in summary["cases"])
        assert all((temp/"review"/c["comparison_image"]).exists() for c in summary["cases"])
        predictions=run/"evaluation/test_predictions.csv"
        frame=pd.read_csv(predictions)
        frame.loc[0,"label"]=1-int(frame.loc[0,"label"])
        frame.to_csv(predictions,index=False)
        try:
            compare(root,manifests,run,temp/"invalid")
        except ValueError:
            pass
        else:
            raise AssertionError("Changed test label was not rejected.")
    print("PASS: fixed-split review, case export, missing-category handling and tampered-label rejection.")
    print("Synthetic fixture only. No real-model evaluation.")


if __name__=="__main__":
    main()
