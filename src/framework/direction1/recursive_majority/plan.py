"""Versioned study identities and deterministic array coordinates."""

import yaml

from ..artifacts import digest, read_json


def read(raw):
    identity = read_json(raw/"manifest.json")
    path = raw/"config.yaml"
    if identity["config_sha256"] != digest(path):
        raise ValueError("Frozen configuration changed")
    plan = yaml.safe_load(path.read_text())
    if plan["dataset_id"]!="recursive_majority_27_v1" or plan["version"]!=1:
        raise ValueError("Unexpected experiment contract")
    return plan,identity


def modes(plan,depth):
    for sites in plan["site_sets"][depth]:
        suffix = "-".join(sites)
        yield dict(name="raw-"+suffix,sites=sites,width=0)
        yield dict(name="code-"+suffix,sites=sites,width=plan["width"])
    sensitivity = plan["sensitivity"]
    if depth==sensitivity["depth"]:
        yield dict(name="code-"+"-".join(sensitivity["sites"])+"-matched",sites=sensitivity["sites"],
                   width=sensitivity["width"])


def entries(plan, depth, stage):
    configs = list(modes(plan,depth))
    learned = [item for item in configs if item["width"]]
    if stage=="development":
        return [(m,value,-1) for m in learned for value in plan["lambdas"]]
    if stage=="teacher":
        return [plan["dev_teacher"],*plan["teachers"]]
    return [(m,None,i) for m in (learned if stage=="confirmation" else configs) for i in range(len(plan["teachers"]))]


def teacher_dir(raw,depth,seed):
    return raw/f"t{depth}"/"teachers"/str(seed)


def dictionary_dir(raw,depth,mode,replica,coefficient=None):
    p = raw/f"t{depth}"/("development" if replica<0 else "confirmation")/mode["name"]
    return p/f"lambda-{coefficient:g}" if replica<0 else p/str(replica)


def cart_dir(raw,depth,mode,replica):
    return raw/f"t{depth}"/"cart"/mode["name"]/str(replica)
