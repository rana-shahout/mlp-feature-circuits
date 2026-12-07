"""BatchTopK quality campaign on the frozen development splits."""

import argparse
import os
from pathlib import Path
import time

import torch

from ..artifacts import digest, read_json, save_json
from ..run import config_for, cuda, load_teacher, lock, split
from ..training import save_torch
from .calibration import rank
from .checkpoints import load_encoder
from .campaign import verified
from .diagnostics import development_probe, fidelity_gaps, readiness, utilization
from .evaluation import evaluate
from .objectives import Dictionary
from .optimization import fit
from .repair import context, development
from .selection import schedule_for_rows


def banks(raw, dataset, device):
    manifest, plan = context(raw)
    source = Path(manifest["sources"][dataset])
    if dataset in ("mnist", "digits8x8"):
        teacher, data, identity, _ = development(source, dataset, device)
        identity.pop("git_commit")
    else:
        info, data = verified(source)
        identity = dict(teacher=info["checkpoint_hash"], targets=info["target_hash"], splits=data["hashes"])
        teacher = load_teacher(source, config_for(source), device)
        targets = torch.load(source/"targets.pt", map_location="cpu", weights_only=True)
        fx, sx = (torch.from_numpy(split(source, data, key)[0]) for key in ("fit", "select"))
        data = tuple(t.to(device) for t in (fx, targets["fit"], sx, targets["select"]))
    if manifest["identities"][dataset] != identity:
        raise ValueError("Frozen benchmark identity changed")
    teacher.eval().requires_grad_(False)
    architecture = (784 if dataset == "mnist" else 64, 256, 2 if dataset == "dnf" else 10)
    assert (teacher.W1.in_features, teacher.W1.out_features, teacher.W2.out_features) == architecture
    torch.testing.assert_close(teacher(data[0][:64]), data[1][:64], atol=2e-4, rtol=2e-4)
    return teacher, data, identity | {"git_commit": manifest["git_commit"]}, plan


@torch.no_grad()
def scores_report(model, x, batch, k):
    histogram = torch.zeros(model.encoder.affine.out_features+1, device=x.device, dtype=torch.long)
    count = torch.zeros_like(model.age)
    stats = []
    for chunk in x.split(batch):
        scores = model.encoder.scores(chunk)
        positives = scores.gt(0)
        histogram += torch.bincount(positives.sum(1), minlength=len(histogram))
        count += positives.sum(0)
        if len(stats) < 8:
            stats.append(scores.flatten())
    def quantiles(values):
        return torch.quantile(values.float(), values.new_tensor([0,.01,.25,.5,.75,.99,1.]).float()).tolist()
    return dict(positive_l0=float((histogram * torch.arange(len(histogram), device=x.device)).sum())/len(x),
                positive_histogram=histogram.tolist(), positive_frequency=(count/len(x)).tolist(),
                fraction_positive_below_k=float(histogram[:k].sum())/len(x),
                score_quantiles=quantiles(torch.cat(stats)),
                bias_quantiles=quantiles(model.encoder.affine.bias),
                encoder_row_norm_quantiles=quantiles(model.encoder.affine.weight.norm(dim=1)),
                threshold=float(model.encoder.cutoff))


def settings(plan, dataset, family, seed, rows, k, passes, *, variant="unit", recover=False,
             gate="batchtopk", beta=1., width=None):
    spec = plan[dataset]
    s = plan["training"] | dict(family=family, gate=gate, seed=seed, width=width or spec["width"],
        k=k, batch=spec["batch"], beta=beta, dense=gate=="relu", batch_recovery_protocol=plan["protocol"],
        calibration="fit_global_quantile_v1", normalization="unit" if variant=="unit" else "none",
        scaled_unconstrained_init=variant!="unit", initial_bias=.05 if recover else 0.,
        residual_recovery=recover, lambda_=0.)
    s["lambda"] = s.pop("lambda_")
    if gate == "relu":
        s["aux"] = 0.
    if recover:
        s.update(aux=.0625, aux_k=64, recycle_limit=16)
    epochs = dict(maximum=passes, minimum=passes, lr_warmup=.5, sparsity_warmup=1.,
                  evaluate=spec["evaluate"], patience=passes, dead_window=spec["dead_window"],
                  recycle_every=spec["dead_window"] if recover else 0)
    s = schedule_for_rows(s, epochs, rows)
    if variant == "alternating":
        s.update(alternate_every=max(1, round(4*rows/s["batch"])), alternate_ridge=.0001)
    return s


def run_fit(raw, dataset, group, label, inputs, s, parent=None):
    teacher, bank, prov, plan = inputs
    folder = raw/"fits"/dataset/group/label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"state.pt"
    initial = None
    if parent:
        parent_path = Path(parent["checkpoint"])
        fingerprint = digest(parent_path)
        if parent.get("sha256", fingerprint) != fingerprint:
            raise ValueError("Parent checkpoint hash changed")
        initial = torch.load(parent_path, map_location="cpu", weights_only=True)["best"]
        prov = prov | {"parent": str(parent_path), "parent_sha256": fingerprint}
    with lock(folder/".lock"):
        if (folder/"failure.json").exists():
            return None
        if (folder/"metrics.json").exists():
            row = read_json(folder/"metrics.json")
            imported = read_json(raw/"manifest.json").get("reused_run", {}).get("git_commit")
            valid_provenance = (prov, prov | {"git_commit": imported}) if imported else (prov,)
            if row["settings"] != s or row["provenance"] not in valid_provenance:
                raise ValueError("Completed fit identity mismatch")
            return row
        started = time.monotonic()
        try:
            model, history, index, ever = fit(s, prov, plan["targets"], teacher, *bank, path, initial=initial)
        except RuntimeError as error:
            if group in ("controls", "smoke") or "for gradients from `parameters` is non-finite" not in str(error):
                raise
            save_json(folder/"failure.json",dict(dataset=dataset,group=group,label=label,
                settings=s,provenance=prov,reason=str(error),checkpoint=str(path),
                job=os.environ.get("SLURM_JOB_ID")))
            print(f"Failed numerical fit {dataset} {group} {label}: {error}",flush=True)
            return None
        fx, fy, sx, sy = bank
        diag = utilization(model, *bank, teacher, s["batch"], ever)
        probe = development_probe(model, *bank, s["batch"], plan["ridge_strengths"])
        activity = {name: scores_report(model, x, s["batch"], s["k"])
                    for name,x in (("fit",fx),("select",sx))}
        competitive = {name:evaluate(model, teacher, x, y, s["batch"], train_gate=True)
                       for name,x,y in (("fit",fx,fy),("select",sx,sy))}
        deployed = model.encoder
        sample = sx[:7]
        columns = torch.arange(0, s["width"], 3).tolist()
        expected = deployed(sample)
        torch.testing.assert_close(expected[:, columns], deployed.features(sample, columns))
        torch.testing.assert_close(expected, torch.cat([deployed(a) for a in sample.split(1)]))
        save_torch(folder/"encoder.pt", deployed.export())
        restored = load_encoder(folder/"encoder.pt", device=sx.device)
        torch.testing.assert_close(expected, restored(sample))
        row = dict(dataset=dataset, group=group, label=label, settings=s, provenance=prov,
                   selected=history[index], initial=history[0], last=history[-1], probe=probe, competitive=competitive,
                   score_audit=activity, checkpoint=str(path), encoder=str(folder/"encoder.pt"),
                   flags=readiness(s,diag,history[index]["stable"],s["k"],plan["targets"],s["dense"]),
                   gaps=fidelity_gaps(s,diag), runtime=time.monotonic()-started,
                   job=os.environ.get("SLURM_JOB_ID"), gpu=torch.cuda.get_device_name(sx.device) if sx.is_cuda else None, **diag)
        save_json(folder/"metrics.json", row)
        return row


def audit(raw, device):
    _, plan = context(raw)
    old = Path(read_json(raw/"manifest.json")["sources"]["mnist"])
    teacher, bank, _, _ = banks(raw, "mnist", device)
    fx, fy, sx, sy = bank
    result = []
    for path in sorted((old/"fits/mnist/evaluation").glob("*-batchtopk-*/metrics.json")):
        row = read_json(path)
        state = torch.load(row["state"], map_location="cpu", weights_only=True)
        model = Dictionary(fx, fy, row["settings"])
        variants = {"selected": state["best"]}
        if "unconstrained" in state["alternatives"]:
            variants["unconstrained"] = state["alternatives"]["unconstrained"][0]
        for label, weights in variants.items():
            model.load_state_dict(weights)
            k, batch = row["settings"]["k"], row["settings"]["batch"]
            selected_index = state["selection"]["unconstrained"] if label=="unconstrained" else state["best_index"]
            result.append(dict(family=row["settings"]["family"], seed=row["settings"]["seed"],
                selection=state["selection"], variant=label, checkpoint=row["state"],
                fit_scores=scores_report(model, fx, batch, k), select_scores=scores_report(model, sx, batch, k),
                fit=evaluate(model, teacher, fx, fy, batch),
                select=evaluate(model, teacher, sx, sy, batch),
                fit_competitive=evaluate(model, teacher, fx, fy, batch, train_gate=True),
                select_competitive=evaluate(model, teacher, sx, sy, batch, train_gate=True),
                selected_history=row["history"][selected_index], diagnostics_history=[
                    {key:h[key] for key in ("step","optimization","dead","calibration","selection")} for h in row["history"]]))
    if len(result)!=40:
        raise ValueError(f"Expected both selected and unconstrained for 20 historical fits, found {len(result)}")
    save_json(raw/"historical-audit.json", result)


def controls(raw, dataset, family, inputs):
    teacher, bank, _, plan = inputs
    spec = plan[dataset]
    width = max(spec["width"], 256) if family=="tc" else spec["width"]
    s = settings(plan,dataset,family,plan["development_seed"],len(bank[0]),width,spec["passes"]*3,
                 variant="none" if family in ("tc","joint") else "unit",gate="relu",width=width)
    result = run_fit(raw,dataset,"controls",family,inputs,s)
    # This guard tests learnability, with separate readiness flags retained.
    primary = set(result["flags"]) & {"input_fidelity","output_fidelity"}
    if result["select"]["main"] >= .6*result["initial"]["select"]["main"] or result["select"]["main"] >= .5:
        raise RuntimeError(f"No optimization progress for {dataset} {family}")
    if family == "tc":
        exact = Dictionary(bank[0],bank[1],s)
        with torch.no_grad():
            exact.encoder.affine.weight.zero_()
            exact.encoder.affine.bias.zero_()
            exact.encoder.affine.weight[:256] = teacher.W1.weight
            exact.encoder.affine.bias[:256] = teacher.W1.bias + teacher.W1.weight @ exact.encoder.center
            exact.output_head.weight.zero_()
            exact.output_head.weight[:,:256] = teacher.W2.weight
            exact.output_head.bias.copy_(teacher.W2.bias)
            torch.testing.assert_close(exact.output_head(exact.encoder(bank[2][:128])),bank[3][:128],
                                       atol=2e-4,rtol=2e-4)
    print("learned control readiness", dataset, family, sorted(primary), flush=True)
    if family=="sae":
        x, _, held, _ = bank
        centered = x - x.mean(0)
        _, directions = torch.linalg.eigh(centered.T @ centered / len(x))
        refs = []
        for k in reversed(spec["grid"]):
            basis = directions[:,-min(k,x.shape[1]):]
            refs.append(dict(dim=min(k,x.shape[1]), **{name:float(((a-(a@basis)@basis.T).square().mean()) /
                x.var(0,unbiased=False).mean()) for name,a in (("fit",centered),("select",held-x.mean(0)))}))
        save_json(raw/f"{dataset}-pca.json",refs)


def development_grid(raw, dataset, family, inputs):
    _, bank, _, plan = inputs
    spec = plan[dataset]
    seed = plan["development_seed"]
    rows = len(bank[0])
    group = "development"
    anchor = spec["anchor"]
    passes = spec["passes"]

    def direct(k, budget, variant, recover, label, beta=1.):
        s = settings(plan,dataset,family,seed,rows,k,budget,variant=variant,recover=recover,beta=beta)
        stage_steps = settings(plan,dataset,family,seed,rows,k,passes)["steps"]
        s["steps"] = s["min_steps"] = stage_steps * round(budget / passes)
        return run_fit(raw,dataset,group,f"{family}-{label}",inputs,s)

    def ordering(row):
        return rank(row,row["settings"]["k"],plan["targets"]["relative_l0"])

    candidates = [("unit",False), ("unit",True)]
    if family in ("tc","joint"):
        candidates += [("none",False), ("none",True), ("alternating",True)]
    pilot = [(direct(anchor,2*passes,v,r,f"pilot-{v}-{int(r)}"),v,r) for v,r in candidates]
    _, variant, recover = min((entry for entry in pilot if entry[0] is not None),key=lambda entry:ordering(entry[0]))
    all_rows = []
    parent = None
    for i,k in enumerate(spec["grid"],start=1):
        d = direct(k,i*passes,variant,recover,f"direct-{k}")
        if d is not None:
            all_rows.append(d)
        if i==1 or parent is not None:
            s = settings(plan,dataset,family,seed,rows,k,passes,variant=variant,recover=recover)
            p = run_fit(raw,dataset,group,f"{family}-progressive-{k}",inputs,s,parent=parent)
            if p is not None:
                all_rows.append(p)
            # Advance only after the current stage can sustain near-target activity and useful fidelity.
            limits = {"lx": .30, "ly": .20, "oa": .15}
            from .diagnostics import relevant
            if p is None or ordering(p)[0] or any(p["select"][key]>limits[key] for key in relevant(s)):
                parent = None
            else:
                parent = p
    winner = min((r for r in all_rows if r["settings"]["k"]==anchor),key=ordering)
    if family in ("joint","oa"):
        for beta in (.25,4.):
            weighted = direct(anchor,2*passes,variant,recover,f"beta-{beta}",beta)
            if weighted is not None:
                all_rows.append(weighted)
        # Compare using fixed constituent readiness ratios, independent of the training weight.
        from .diagnostics import relevant
        def weight_order(r):
            scales = {"lx":plan["targets"]["input_nmse"],"ly":plan["targets"]["output_nmse"],
                      "oa":plan["targets"]["output_nmse"]}
            return (*ordering(r)[:2], max(r["select"][k]/scales[k] for k in relevant(r["settings"])))
        winner=min((r for r in all_rows if r["settings"]["k"]==anchor),key=weight_order)
    # A separate diagnostic with extra compute when deployment materially degrades fidelity.
    if winner["select"]["main"] - winner["competitive"]["select"]["main"] > .02:
        s = settings(plan,dataset,family,seed,rows,anchor,4,variant=variant,
                     beta=winner["settings"]["beta"])
        s.update(fixed_deployment_tuning=True, aux=0., lr=s["lr"]*.2)
        run_fit(raw,dataset,group,f"{family}-fixed-threshold-extra",inputs,s,parent=winner)
    chain = [winner["settings"]]
    while winner["provenance"].get("parent"):
        winner=read_json(Path(winner["provenance"]["parent"]).with_name("metrics.json"))
        chain.insert(0,winner["settings"])
    target = raw/"choices"/dataset
    target.mkdir(parents=True,exist_ok=True)
    save_json(target/f"{family}.json",dict(chain=chain,variant=variant,recover=recover))


def final(raw, dataset, family, inputs):
    _, _, _, plan = inputs
    choice = read_json(raw/"choices"/dataset/f"{family}.json")
    for seed in plan["evaluation_seeds"]:
        parent = None
        chain = choice["chain"]
        for i,s in enumerate(chain,1):
            group = "evaluation" if i==len(chain) else "evaluation-lineage"
            parent = run_fit(raw,dataset,group,f"{family}-{seed}-{i}",inputs,s|{"seed":seed},parent)
            if parent is None:
                break


def smoke(raw, device):
    from src.models import OriginalMLP

    _, plan = context(raw)
    torch.manual_seed(43)
    x = torch.randn(512, 8, device=device)
    teacher = OriginalMLP(8,16,3).to(device).eval().requires_grad_(False)
    y = teacher(x)
    bank = (x[:384],y[:384],x[384:],y[384:])
    for family in plan["families"]:
        s = settings(plan,"digits8x8",family,43,384,8,16,width=32,
                     variant="alternating" if family in ("tc","joint") else "unit",recover=True)
        s.update(batch=48,steps=128, min_steps=128,eval_every=16,lr_warmup=2,sparsity_warmup=4,
                 recycle_every=8,dead_after=192,lr=.004)
        row = run_fit(raw,"fixture","smoke",family,(teacher,bank,{"seed":43},plan),s)
        if not row["select"]["main"] < .75*row["initial"]["select"]["main"]:
            raise RuntimeError(f"BatchTopK smoke did not learn for {family}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("audit","smoke","controls","development","evaluation","report"))
    cli.add_argument("raw",type=Path)
    cli.add_argument("--dataset",choices=("mnist","dnf","digits8x8"))
    a = cli.parse_args()
    torch.set_num_threads(1)
    if a.stage == "report":
        from .batch_quality_report import report
        report(a.raw)
    elif a.stage == "audit":
        audit(a.raw,torch.device("cpu"))
    elif a.stage == "smoke":
        smoke(a.raw,cuda())
    else:
        inputs = banks(a.raw,a.dataset,cuda())
        family = inputs[-1]["families"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
        {"controls":controls,"development":development_grid,"evaluation":final}[a.stage](a.raw,a.dataset,family,inputs)


if __name__ == "__main__":
    main()
