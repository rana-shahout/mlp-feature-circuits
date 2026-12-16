"""One development dictionary seed. SELECT only, with FIT calibration."""

import os
import torch
import yaml
from .data import ROOT, split, require
from .learn import restore
from ..training import predictions, save_torch
from ..dictionary.optimization import fit
from ..dictionary.batch_quality import settings
from ..dictionary.checkpoints import load_dictionary
from ..artifacts import digest, save_json


def ridge(a, b, x, alpha):
    a, b, x = a.double(), b.double(), x.double()
    am, bm = a.mean(0), b.mean(0)
    a = a - am
    gram = a.T @ a
    gram.diagonal().add_(alpha * len(a))
    weight = torch.linalg.solve(gram, a.T @ (b - bm))
    return ((x - am) @ weight + bm).float(), dict(weight=weight.cpu(), bias=(bm - am @ weight).cpu())


def audit(st, lock):
    cfg = st.cfg
    opt = cfg["audit"]
    task = st.task
    teacher = restore(lock["development"], st.device)
    x = split(st.meta, task, "FIT", st.device)[0]
    v, truth, _ = split(st.meta, task, "SELECT", st.device)
    y, t = predictions(teacher, x), predictions(teacher, v)
    base = yaml.safe_load((ROOT / "configs/framework/batchtopk-quality-v1.yaml").read_text())
    width, k, batch, epochs = opt.get(task, opt["boolean"])
    base["custom"] = dict(width=width, batch=batch, evaluate=2, dead_window=1)
    base["training"]["lr"] = opt["lr"]
    out = []
    artifacts = {}
    for method in opt["methods"]:
        if st.reg and method == "joint_logits":
            continue
        prob = method == "joint" and not st.reg
        fy, sy = (y.softmax(1), t.softmax(1)) if prob else (y, t)
        routes = []
        rec = None
        if method == "raw":
            z, zv = x, v
        else:
            family = "joint" if method.startswith("joint") else method
            s = settings(base, "custom", family, cfg["seeds"]["dictionary"], len(x), k, epochs)
            s["calibration"] = opt["calibration"]
            path = st.root / f"{method}.pt"
            prov = dict(task=task, teacher=lock["development"]["sha256"], data=st.data_hash, method=method)
            model, h, i, _ = fit(s, prov, base["targets"], teacher, x, fy, v, sy, path)
            model = load_dictionary(path, x, fy)
            z, zv = predictions(model.encoder, x), predictions(model.encoder, v)
            artifacts[method] = dict(
                path=str(path),
                sha256=digest(path),
                settings=s,
                provenance=prov,
                cutoff=float(model.encoder.cutoff),
                step=h[i]["step"],
                job=os.getenv("SLURM_JOB_ID"),
            )
            if model.output_head is not None:
                routes.append(("native", model.output_head(zv), prob))
            if model.input_head is not None:
                recon = model.input_head(zv)
                rec = float((recon - v).square().mean() / x.var(0, unbiased=False).mean())
                routes.append(("reconstruction + teacher", predictions(teacher, recon), False))
        pred, coeff = ridge(z, y, zv, opt["ridge"])
        rp = st.root / f"{method}-ridge.pt"
        save_torch(rp, coeff)
        artifacts.setdefault(method, {}).update(ridge_path=str(rp), ridge_sha256=digest(rp))
        routes.append(("ridge", pred, False))
        for name, p, probability in routes:
            mse = float((p - (sy if probability else t)).square().mean())
            score = (
                float((p - truth).square().mean()) / st.scale
                if st.reg
                else float((p.argmax(1) == truth).double().mean())
            )
            out.append(
                dict(
                    task=task,
                    method=method,
                    route=name,
                    score=score,
                    reconstruction_nmse=rec,
                    agreement=None if st.reg else float((p.argmax(1) == t.argmax(1)).double().mean()),
                    output_space="probabilities" if probability else "continuous" if st.reg else "logits",
                    mse=mse,
                    nmse=mse / float((fy if probability else y).var(0, unbiased=False).mean()),
                    activity=float((zv != 0).float().sum(1).mean()),
                    linear_solved=name != "reconstruction + teacher"
                    and (score <= lock["target"] if st.reg else score >= lock["target"]),
                )
            )
    save_json(
        st.root / "audit.json", dict(teacher=lock["development"]["sha256"], artifacts=artifacts, rows=out)
    )
