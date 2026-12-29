"""Small 2-D U-Net; four MRI sequence channels in, binary region logit out."""
import torch
from torch import nn
import torch.nn.functional as F

ARCH="unet2d_msd_whole_region_v1"

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.ReLU(inplace=True),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.ReLU(inplace=True))

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1=block(4,16);self.enc2=block(16,32);self.enc3=block(32,64)
        self.middle=block(64,128)
        self.dec3=block(128+64,64);self.dec2=block(64+32,32);self.dec1=block(32+16,16)
        self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.enc1(x);b=self.enc2(F.max_pool2d(a,2));c=self.enc3(F.max_pool2d(b,2));d=self.middle(F.max_pool2d(c,2))
        def join(v,skip):
            return torch.cat((F.interpolate(v,size=skip.shape[-2:],mode="bilinear",align_corners=False),skip),dim=1)
        d=self.dec3(join(d,c));d=self.dec2(join(d,b));d=self.dec1(join(d,a))
        return self.out(d)

def region_loss(logits,targets):
    bce=F.binary_cross_entropy_with_logits(logits,targets)
    p=logits.sigmoid()
    dice=(2*(p*targets).sum((1,2,3))+1)/(p.sum((1,2,3))+targets.sum((1,2,3))+1)
    return bce+1-dice.mean()

@torch.inference_mode()
def predict(model,a,native_shape,device,batch=8):
    """Evaluate every axial slice, restore native canonical X/Y grid before thresholding."""
    import numpy as np
    model.eval()
    nx,ny,nz=native_shape
    result=[]
    for i in range(0,len(a),batch):
        logits=model(a[i:i+batch].to(device))
        if not torch.isfinite(logits).all():raise ValueError("Nonfinite model output.")
        restored=F.interpolate(logits,size=(ny,nx),mode="bilinear",align_corners=False)
        result.append((restored[:,0]>=0).cpu().numpy())
    return np.ascontiguousarray(np.concatenate(result,axis=0).transpose(2,1,0))

def volume_metrics(pred,target):
    import numpy as np
    if pred.shape!=target.shape or pred.dtype!=np.bool_ or target.dtype!=np.bool_ or not target.any():
        raise ValueError("Evaluation expects aligned binary maps and nonempty reference.")
    tp=int(np.count_nonzero(pred&target));fp=int(np.count_nonzero(pred&~target))
    fn=int(np.count_nonzero(~pred&target));tn=int(np.count_nonzero(~pred&~target))
    return {"dice":2*tp/(2*tp+fp+fn),"iou":tp/(tp+fp+fn),
            "foreground_recall":tp/(tp+fn),"foreground_precision":tp/(tp+fp) if tp+fp else 0.,
            "specificity":tn/(tn+fp) if tn+fp else None,
            "predicted_voxels":tp+fp,"reference_voxels":tp+fn,
            "tp":tp,"fp":fp,"fn":fn,"tn":tn}
