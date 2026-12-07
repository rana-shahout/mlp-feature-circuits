from pathlib import Path

import json

import torch
import yaml

from src.framework.direction1.dictionary.batch_quality import scores_report, settings, smoke
from src.framework.direction1.dictionary.calibration import calibrate_deployment
from src.framework.direction1.dictionary.diagnostics import update_ridge_head
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.dictionary.recovery import recover_starved


PLAN=yaml.safe_load(Path("configs/framework/batchtopk-quality-v1.yaml").read_text())


def fixture():
    torch.manual_seed(141)
    x=torch.randn(32,4)
    teacher=torch.nn.Linear(4,2).requires_grad_(False)
    y=teacher(x)
    s=settings(PLAN,"digits8x8","tc",43,len(x),2,4,variant="none",width=8)
    model=Dictionary(x,y,s)
    return x,y,teacher,model


def test_residual_recovery_revives_negative_tc_rows_and_resets_moments():
    x,y,teacher,model=fixture()
    opt=torch.optim.Adam(model.parameters())
    for p in model.parameters():
        p.grad=torch.ones_like(p)
    opt.step()
    with torch.no_grad():
        model.encoder.affine.bias.fill_(-10.)
        model.age.fill_(model.settings["dead_after"])
    scores=model.encoder.scores(x)
    assert scores.max()<0
    assert scores_report(model,x,8,2)["positive_l0"]==0
    zero=model.encoder.activate(scores,train_gate=True)
    _,_,prediction=model.terms(teacher,x,y,zero)
    # Historical AuxK cannot move an encoder row that never clears ReLU.
    aux=model.residual_loss(x,y,None,prediction,scores,model.age>0)
    assert not torch.autograd.grad(aux,model.encoder.affine.weight)[0].any()
    assert recover_starved(model,opt,teacher,x,y,2)==2
    code=model.encoder.activate(model.encoder.scores(x),train_gate=True)
    assert code[:,:2].gt(0).any(dim=0).all() and not code[:,2:].any()
    assert (model.age >= model.settings["dead_after"]).all()
    for param, axis in ((model.encoder.affine.weight,0),(model.encoder.affine.bias,0),(model.output_head.weight,1)):
        moment=opt.state[param]["exp_avg"].movedim(axis,0)
        assert not moment[:2].any() and moment[2:].ne(0).all()
    assert model.input_head is None


def test_alternating_ridge_fits_the_deployment_codes_and_export_is_independent(tmp_path):
    x,y,_,model=fixture()
    cal=calibrate_deployment(model.encoder,x,8,"fit_global_quantile_v1")
    assert cal["exact"]
    z=model.encoder(x).detach()
    y=z@torch.randn(8,2)+.3
    opt=torch.optim.Adam(model.parameters())
    previous=(model.output_head(z)-y).square().mean()
    update_ridge_head(model,opt,x,y,8,.0001)
    assert (model.output_head(z)-y).square().mean()<previous*.001
    path=tmp_path/"encoder.pt"
    torch.save(model.encoder.export(),path)
    from src.framework.direction1.dictionary.checkpoints import load_encoder
    restored=load_encoder(path)
    torch.testing.assert_close(restored.cutoff,model.encoder.cutoff)
    torch.testing.assert_close(restored.features(x,[6,2,1]),z[:,[6,2,1]])
    torch.testing.assert_close(torch.cat([restored(c) for c in x.split(3)]),z)



def test_quality_smoke_publishes_all_objectives(tmp_path):
    from src.framework.direction1.artifacts import digest

    config=tmp_path/"config.yaml"
    config.write_text(yaml.safe_dump(PLAN))
    (tmp_path/"manifest.json").write_text(json.dumps({"config_sha256":digest(config)}))
    smoke(tmp_path,torch.device("cpu"))
    for family in PLAN["families"]:
        output=tmp_path/"fits"/"fixture"/"smoke"/family
        assert (output/"encoder.pt").is_file()
        assert (output/"state.pt").is_file()
        assert (output/"metrics.json").is_file()


def test_nonfinite_candidate_is_saved_without_aborting_the_campaign(tmp_path, monkeypatch):
    from src.framework.direction1.dictionary import batch_quality

    def diverge(*args, **kwargs):
        raise RuntimeError("The total norm for gradients from `parameters` is non-finite")

    monkeypatch.setattr(batch_quality, "fit", diverge)
    x,y,teacher,model=fixture()
    bank=(x,y,x,y)
    args=(tmp_path,"fixture","development","divergent",(teacher,bank,{"fixture":141},PLAN),model.settings)
    assert batch_quality.run_fit(*args) is None
    path=tmp_path/"fits"/"fixture"/"development"/"divergent"/"failure.json"
    assert json.loads(path.read_text())["label"]=="divergent"
    assert batch_quality.run_fit(*args) is None
