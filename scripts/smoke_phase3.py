"""CPU smoke test using fixture-only random model weights and synthetic image pixels."""
import json
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
import torch

from ml.classification.common import DATA_CONFIG
from ml.classification.infer import predict
from ml.classification.model import build_model, atomic_save
from ml.explainability.service import ExplanationService


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        config=json.loads(DATA_CONFIG.read_text())
        checkpoint=root/"fixture.pt"
        atomic_save({"schema_version":1,"architecture":"efficientnet_b0","class_to_index":config["class_to_index"],
                     "preprocessing":config,"epoch":0,"model_state_dict":build_model().state_dict()},checkpoint)
        image=root/"synthetic.png"
        Image.fromarray(np.random.default_rng(1).integers(0,256,(456,700,3),dtype=np.uint8)).save(image)
        expected=predict(image,checkpoint)
        service=ExplanationService(checkpoint)
        output=root/"result"
        metadata=service.explain(image,output,"breast_histopathology")
        assert metadata["experimental_prediction"]==expected["experimental_prediction"]
        for label in ("benign","malignant"):
            assert abs(metadata["model_scores"][label]-expected["model_scores"][label])<1e-5
        assert metadata["native_heatmap_shape"]==[7,7]
        assert all(p.grad is None for p in service.model.parameters())
        expected_files={"original.png","model_input.png","heatmap.png","crop_overlay.png","overlay.png","observed_mask.png","comparison.png","result.json"}
        assert expected_files=={p.name for p in output.iterdir()}
        assert Image.open(output/"overlay.png").size==(700,456)
        assert Image.open(output/"heatmap.png").size==(224,224)
        print("PASS: actual EfficientNet-B0 CPU forward/gradient, Phase 2 score parity, geometry, exports and hook cleanup.")
        print("Synthetic fixture only — no cancer interpretation or real checkpoint validation.")


if __name__=="__main__":
    main()
