import itertools
from pathlib import Path

import pytest
import torch
import yaml

from src.framework.direction1.dictionary.calibration import refine
from src.framework.direction1.dictionary.checkpoints import load_dictionary, load_encoder
from src.framework.direction1.dictionary.diagnostics import probe, utilization
from src.framework.direction1.dictionary.objectives import Dictionary
from src.framework.direction1.dictionary.optimization import fit
from src.framework.direction1.dictionary.recovery import recycle
from src.framework.direction1.dictionary_v3.campaign import FAMILIES, GATES, exact_controls, parameters
from src.models import OriginalMLP


def fixture():
    torch.manual_seed(42)
    plan=yaml.safe_load(Path("configs/framework/dictionary-v3/development.yaml").read_text())
    teacher=OriginalMLP(5,9,3).requires_grad_(False)
    x=torch.randn(48,5)
    return plan,teacher,x,teacher(x)


def test_native_capacity_and_signed_identity():
    plan,teacher,x,y=fixture()
    with torch.no_grad():
        result=exact_controls(teacher,x,y,plan)
    assert result["input_mse"] < 1e-12
    assert result["native_tc_mse"] < 1e-12


@pytest.mark.parametrize("family,gate",list(itertools.product(FAMILIES,GATES)))
def test_training_probe_and_diagnostics(tmp_path,family,gate):
    plan,teacher,x,y=fixture()
    params=parameters(plan,family,gate,8,3,43,steps=4,min_steps=0,eval_every=1,batch=8,
                      dead_after=12,lr_warmup=0,sparsity_warmup=0,**{"lambda":.01})
    model,history,best,ever=fit(params,{"source":"fixture"},plan["targets"],teacher,
                               x[:32],y[:32],x[32:],y[32:],tmp_path/"state.pt")
    assert history[-1]["optimization"]["grad"]>0
    diag=utilization(model,x[:32],y[:32],x[32:],y[32:],teacher,8,ever)
    assert sum(diag["select"]["histogram"])==16
    assert best<len(history)
    assert 0 <= probe(model,x[:32],y[:32],x[32:],y[32:],8)["select"]["agreement"] <= 1
    assert diag["training"]["dead"]==history[best]["dead"]
    assert all(p.grad is None for p in teacher.parameters())

    restored = load_dictionary(tmp_path / "state.pt", x[:32], y[:32])
    torch.save(model.encoder.export(), tmp_path / "encoder.pt")
    exported = load_encoder(tmp_path / "encoder.pt")
    indices = [3, 0, 5]
    expected = model.encoder(x)
    torch.testing.assert_close(restored.encoder(x), expected)
    torch.testing.assert_close(exported(x), expected)
    for original, loaded in ((model.input_head, restored.input_head),
                             (model.output_head, restored.output_head)):
        if original is not None:
            torch.testing.assert_close(original(expected), loaded(expected))
        else:
            assert loaded is None
    if gate == "topk":
        with pytest.raises(ValueError, match="Competitive TopK"):
            exported.features(x, indices)
    else:
        torch.testing.assert_close(exported.features(x, indices), expected[:, indices])


def test_refinement_and_recovery():
    assert refine([{"coefficient":.01,"l0":27},{"coefficient":.09,"l0":5}],16)==pytest.approx(.03)
    plan,teacher,x,y=fixture()
    p=parameters(plan,"tc","jump",8,3,43,dead_after=12)
    model=Dictionary(x,y,p)
    optimizer=torch.optim.AdamW(model.parameters())
    for param in model.parameters():
        optimizer.state[param]["exp_avg"]=torch.ones_like(param)
    model.age[:2]=12
    assert recycle(model,optimizer,teacher,x,y,1)==1
    assert model.age[:2].tolist()==[0,12]
    assert optimizer.state[model.encoder.log_threshold]["exp_avg"][0]==0
    assert optimizer.state[model.output_head.weight]["exp_avg"][:,0].count_nonzero()==0
    assert optimizer.state[model.output_head.weight]["exp_avg"][:,1].count_nonzero()>0


def test_resume_same_identity(tmp_path):
    plan,teacher,x,y=fixture()
    p=parameters(plan,"joint","jump",8,3,43,steps=6,min_steps=4,eval_every=2,batch=8,
                 adaptive=True,sparsity_warmup=0,lr_warmup=0,**{"lambda":.01})
    args=(p,{"source":"fixture"},plan["targets"],teacher,x[:32],y[:32],x[32:],y[32:])
    fit(*args,tmp_path/"resumed.pt",stop=2)
    resumed,_,_,_=fit(*args,tmp_path/"resumed.pt")
    direct,_,_,_=fit(*args,tmp_path/"direct.pt")
    torch.testing.assert_close(resumed.encoder(x),direct.encoder(x),rtol=0,atol=0)
    with pytest.raises(ValueError,match="identity"):
        fit(p|{"lr":.5},*args[1:],tmp_path/"resumed.pt")
