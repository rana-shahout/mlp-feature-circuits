import numpy as np
import pytest
import torch

from src.models import OriginalMLP
from src.framework.direction1.cart import core
from src.framework.direction1.cart.two_encoder_tree import Features, checked_lock, lazy_predict, macs
from src.framework.direction1.dictionary.two_encoder import Dictionary, export_encoder, optimize


def test_joint_projection_and_gradient():
    model = Dictionary(2,3,2,2,"mixed")
    with torch.no_grad():
        model.encoder.encoder1.weight.fill_(2)
        model.encoder.encoder2.weight.fill_(-3)
    assert model.encode(torch.tensor([[1.,0.]]),torch.tensor([[1.,0.,0.]])).sum()==0
    x = torch.ones(4,2)
    h = -torch.ones(4,3)
    z,pred = model(x,h)
    explicit = torch.nn.functional.linear(torch.cat((x,h),1),torch.cat((
        model.encoder.encoder1.weight,model.encoder.encoder2.weight),1),model.encoder.b_enc).relu()
    torch.testing.assert_close(z,explicit)
    torch.testing.assert_close(model.encoder(x,h,[1]),z[:,[1]])
    (pred.square().mean()+model.penalty(z)).backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())


@pytest.mark.parametrize("q",[2,10])
def test_exact_hidden_control_and_export(tmp_path,q):
    torch.manual_seed(q)
    teacher=OriginalMLP(3,8,q).eval().requires_grad_(False)
    x=torch.randn(50,3)
    h=teacher.hidden(x)[1]
    y=teacher(x)
    model=Dictionary(3,8,q,2*q,"mixed")
    model.normalize_fit(x,h,y)
    with torch.no_grad():
        model.encoder.encoder1.weight.zero_()
        w=teacher.W2.weight*model.encoder.scale2/model.scale_y
        bias=(teacher.W2(model.encoder.mean2)-model.mean_y)/model.scale_y
        model.encoder.encoder2.weight.copy_(torch.cat((w,-w)))
        model.encoder.b_enc.copy_(torch.cat((bias,-bias)))
        eye=torch.eye(q)
        model.decoder.weight.copy_(torch.cat((eye,-eye),1))
        model.decoder.bias.zero_()
    z,pred=model(x,h)
    torch.testing.assert_close(pred*model.scale_y+model.mean_y,y,atol=1e-6,rtol=1e-6)
    penalty=model.penalty(z)
    with torch.no_grad():
        model.encoder.encoder1.weight[0].mul_(3)
        model.encoder.encoder2.weight[0].mul_(3)
        model.encoder.b_enc[0].mul_(3)
        model.decoder.weight[:,0].div_(3)
    nz,npred=model(x,h)
    torch.testing.assert_close(npred,pred)
    torch.testing.assert_close(model.penalty(nz),penalty)
    path=tmp_path/"export.pt"
    spec=dict(mode="mixed",d=3,m=8,width=2*q,benchmark="test",sites=["input","hidden_post_relu"])
    export_encoder(path,model,teacher,spec)
    from src.framework.direction1.artifacts import digest
    extractor=Features("mixed",dict(export=str(path),export_sha256=digest(path),contract=spec),
                       {"teacher_sha256":"test"})
    with torch.no_grad():
        teacher.W2.weight.zero_()
        torch.testing.assert_close(extractor(x),nz)
        inputs=extractor(x).numpy()
        tree=core.fit(inputs,y.numpy(),{"max_depth":3},4,1.)
        import joblib

        treefile=tmp_path/"tree.joblib"
        joblib.dump(tree,treefile)
        restored=joblib.load(treefile)
        np.testing.assert_allclose(restored.predict(inputs),np.stack(
            [lazy_predict(restored,extractor,row[None])[0] for row in x]))
    with pytest.raises(ValueError,match="teacher or mode"):
        Features("mixed",dict(contract=spec),{"teacher_sha256":"changed"})


def test_resume_and_test_barrier(tmp_path):
    teacher=OriginalMLP(3,8,2).eval().requires_grad_(False)
    x=torch.randn(32,3)
    bank=(x,teacher.hidden(x)[1],teacher(x),torch.zeros(len(x),dtype=torch.long))
    settings=dict(mode="mixed",width=12,seed=7,steps=8,warmup=2,evaluate=2,lr_warmup=2,**{"lambda":.001})
    args=(bank,bank,settings,{"batch":8,"lr":.003})
    _,a,_,_=optimize(*args,tmp_path/"whole.pt")
    optimize(*args,tmp_path/"resume.pt",stop=4)
    _,b,_,_=optimize(*args,tmp_path/"resume.pt")
    for key in ("last","sampler","optimizer"):
        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    with pytest.raises(ValueError,match="validation lock"):
        checked_lock(tmp_path,{})
    assert macs("mixed",64,256,512,2,False)==(180224,17024)
    assert macs("mixed",64,256,512,2,True)==(0,0)
