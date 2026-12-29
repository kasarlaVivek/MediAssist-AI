import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

from ml.classification.common import DATA_CONFIG
from ml.data.dataset import build_transform
from ml.explainability.gradcam import compute_gradcam
from ml.explainability.inputs import InputRejected, load_valid_image, prepare_input
from ml.explainability.service import POLICY, uncertainty
from ml.explainability.visualize import blend, project_heatmap


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Identity())

    def forward(self,x):
        x=self.features(x)
        return x.mean(dim=(2,3))[:,:2]


class GradCAMTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads(DATA_CONFIG.read_text())
        self.policy=json.loads(POLICY.read_text())

    def test_class_specific_and_hooks(self):
        x=torch.zeros(1,3,8,8)
        x[0,0,:4,:4]=1
        x[0,1,4:,4:]=2
        model=ToyModel()
        a=compute_gradcam(model,x,0)
        b=compute_gradcam(model,x,1)
        self.assertEqual(b.predicted_index,1)
        self.assertEqual(a.target_index,0)
        self.assertEqual(a.status,"available")
        self.assertTrue(np.isfinite(b.heatmap).all())
        self.assertEqual(a.heatmap[1,1],1)
        self.assertEqual(a.heatmap[6,6],0)
        self.assertEqual(b.heatmap[6,6],1)
        self.assertEqual(b.heatmap[1,1],0)
        self.assertEqual(len(model.features[-1]._forward_hooks),0)

    def test_flat_cam(self):
        zero=compute_gradcam(ToyModel(),torch.zeros(1,3,8,8),0)
        self.assertEqual(zero.status,"no_positive_or_spatially_varying_signal")
        self.assertTrue(np.all(zero.heatmap==0))

    def test_exact_preprocessing_and_alignment(self):
        image=Image.fromarray(np.random.default_rng(5).integers(0,256,(456,700,3),dtype=np.uint8))
        tensor,crop,geometry=prepare_input(image,self.config)
        self.assertTrue(torch.equal(tensor,build_transform(False)(image).unsqueeze(0)))
        self.assertEqual(crop.size,(224,224))
        mapped,mask=project_heatmap(np.ones((224,224),np.float32),geometry)
        self.assertEqual(mapped.shape,(456,700))
        self.assertEqual(mask[0,0],0)
        self.assertEqual(mask[228,350],1)
        rgb=np.array(image)
        overlay=blend(rgb,mapped,0.55)
        self.assertTrue(np.array_equal(overlay[mask==0],rgb[mask==0]))
        self.assertTrue(np.array_equal(blend(rgb,np.zeros_like(mapped),0.55),rgb))

    def test_uncertainty(self):
        self.assertEqual(uncertainty([.52,.48],.8)["status"],"uncertain_abstain")
        self.assertEqual(uncertainty([.9,.1],.8)["status"],"score_above_review_threshold")
        self.assertFalse(uncertainty([.9,.1],.8)["calibrated"])

    def test_input_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"image.png"
            Image.fromarray(np.random.default_rng(8).integers(0,256,(256,300,3),dtype=np.uint8)).save(p)
            self.assertEqual(load_valid_image(p,self.policy,"breast_histopathology").size,(300,256))
            with self.assertRaises(InputRejected):
                load_valid_image(p,self.policy,"brain_mri")
            Image.new("RGB",(300,300),(50,80,90)).save(p)
            with self.assertRaises(InputRejected):
                load_valid_image(p,self.policy,"breast_histopathology")
            Image.new("L",(300,300)).save(p)
            with self.assertRaises(InputRejected):
                load_valid_image(p,self.policy,"breast_histopathology")
            Image.new("RGB",(30,30)).save(p)
            with self.assertRaises(InputRejected):
                load_valid_image(p,self.policy,"breast_histopathology")
            p.write_bytes(b"broken")
            with self.assertRaises(InputRejected):
                load_valid_image(p,self.policy,"breast_histopathology")


if __name__=="__main__":
    unittest.main()
