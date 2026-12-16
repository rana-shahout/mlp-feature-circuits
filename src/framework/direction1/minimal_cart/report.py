"""Replay STUDENT_VAL plots from paired budgets and verify the selection locks."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from math import isfinite
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = Path(__file__).resolve().parents[4] / ".agents/skills/research-figures/assets/research.mplstyle"
TASKS = {"or": "Signed DNF OR", "overlap-or": "Higher-overlap OR", "mnist": "MNIST",
         "majority-t2": "Recursive majority T2", "majority-t4": "Recursive majority T4",
         "absolute": "Absolute value", "exactly-one": "Exactly one",
         "overlap-exactly-one": "Higher-overlap exactly one"}
METHODS = dict(raw="RAW", sae="SAE", tc="TC", joint="JOINT", joint_logits="JOINT_logits",
               oa="Output-aware SAE", random="Random", oracle="Clause oracle")
COLORS = dict(zip(METHODS, ["#252525", "#1976ba", "#c95a00", "#76349b", "#cb2063",
                           "#168545", "#747b8f", "#947002"]))
BUDGETS = {"depth": [1,2,3,4,5,6,8,10,12,16,20,24,"unrestricted"],
           "leaves": [2**i for i in range(1,13)] + ["unrestricted"]}
LABELS = {"accuracy": "Task accuracy (%)", "agreement": "Teacher agreement (%)",
          "ground": "Ground-truth NMSE", "nmse": "Teacher-output NMSE",
          "rmse": "Teacher-logit RMSE", "cost": "Teacher-output NMSE",
          "storage": "Full replacement / teacher storage (×)"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def pair(rows, key):
    def value(r):
        if key == "storage":
            return float(r["total_bytes"]) / float(r["teacher_bytes"])
        if key in ("accuracy", "agreement"):
            return 100 * float(r[key])
        return float(r[{"cost":"nmse", "ground":"gt_nmse"}.get(key, key)])
    v = list(map(value, rows))
    require(len(v) == 5 and all(map(isfinite, v)), key)
    return mean(v), stdev(v)


def passes(r, criterion):
    if criterion == "regression":
        return float(r["nmse"]) <= .01 + 1e-14 and float(r["delta"]) <= .001 + 1e-14
    behavior = float(r["agreement"]) >= .99 and float(r["drop"]) <= .005 + 1e-14
    return behavior and (criterion == "behavioral" or
                         (bool(r["nmse"]) and float(r["nmse"]) <= .01 + 1e-14))


def collect(rows, task):
    regression = task == "absolute"
    boolean = task in ("or","overlap-or","exactly-one","overlap-exactly-one")
    methods = [m for m in METHODS if (boolean or m != "oracle")
               and (not regression or m != "joint_logits")]
    groups = defaultdict(list)
    for r in rows:
        if r["task"] != task:
            continue
        require(r["split"]=="STUDENT_VAL" and r["qualified"].lower()==str("exactly-one" not in task).lower(), task)
        key = ((r["sweep"],r["budget"]) if r["route"] == "cart" else (r["route"],""))
        groups[r["method"],*key].append(r)
    expected = {(m,s,str(b)) for m in methods for s in BUDGETS for b in BUDGETS[s]}
    for m in methods:
        expected.add((m,"ridge",""))
        if m in ("tc","joint","joint_logits"):
            expected.add((m,"native",""))
        if m in ("sae","oa","joint","joint_logits"):
            expected.add((m,"reconstruction",""))
    require(set(groups) == expected, (task, set(groups)^expected))
    refs = {}
    for k, g in groups.items():
        require(len(g)==5 and {int(r["replica"]) for r in g}==set(range(5)), k)
        for r in g:
            ref = (r["seed"], float(r["teacher_score"]))
            require(ref == refs.setdefault(r["replica"],ref), k)
    require(len({v[0] for v in refs.values()}) == 5, task)
    return methods, dict(groups)


def curves(title, methods, groups, kind, regression):
    fig, axes = plt.subplots(1,2,figsize=(16,8))
    label = "Teacher-output RMSE" if regression and kind=="rmse" else LABELS[kind]
    fig.suptitle(title+" · Input x")
    for ax, sweep in zip(axes, BUDGETS):
        ax.set_title("Depth cap" if sweep=="depth" else "Leaf cap")
        xkey, xlabel = (("depth","Realized depth") if sweep=="depth" else ("nodes","Total nodes"))
        if kind=="cost":
            xkey, xlabel = "total_bytes","Encoder + CART (bytes)"
        if xkey!="depth":
            ax.set_xscale("symlog", linthresh=1)
        if kind=="storage":
            ax.set_yscale("symlog", linthresh=.1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(label)
        score = pair(groups["raw",sweep,"unrestricted"],"teacher_score")[0]
        reference = dict(accuracy=100*score, agreement=100, ground=score, storage=1).get(kind,0)
        ax.axhline(reference,color="#565656",ls="--",lw=1.7)
        for i,m in enumerate(methods):
            if m=="oracle" and kind in ("cost","storage"):
                continue
            data = [groups[m,sweep,str(b)] for b in BUDGETS[sweep]]
            x,dx = zip(*(pair(g,xkey) for g in data))
            y,dy = zip(*(pair(g,kind) for g in data))
            ax.errorbar(x,y,xerr=dx,yerr=dy,color=COLORS[m],elinewidth=.95,capsize=0,
                        lw=1.9,marker="osD^"[i%4],ms=5,markevery=3,
                        ls=["-","--","-.",":"][i//2],label=METHODS[m])
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4)
    fig.subplots_adjust(bottom=.29,top=.81,wspace=.33)
    return fig


def grid(title, methods, columns, values):
    fig, ax = plt.subplots(figsize=(18,1.1*len(methods)+2))
    ax.axis("off")
    ax.set_title(title)
    table = ax.table(cellText=[[METHODS[m].replace("aware ","aware\n"),*values[m]] for m in methods],
                     colLabels=["Input x",*columns],cellLoc="center",bbox=(0,0,1,.98))
    table.auto_set_font_size(False)
    table.set_fontsize(18)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(["#eaf1f6","#f7f9fa"][row%2] if row else "#d6e2eb")
        if row and col==0:
            cell.set_text_props(color=COLORS[methods[row-1]],weight="bold")
        if cell.get_text().get_text() in ("N/A","UNMET"):
            cell.set_text_props(color="#555555")
    return fig


def smallest(title, methods, groups, criteria, locks, lines):
    columns = [(s,c) for c in criteria for s in BUDGETS]
    values = defaultdict(list)
    lines.extend(["", "|Method|Criterion|Sweep|Required|First cap|Nodes ± SD|Passes at cap|",
                  "|---|---|---|---|---|---|---|"])
    for m in methods:
        for s,c in columns:
            for n in (4,5):
                cell = "UNMET"
                nodes = count = "—"
                for b in BUDGETS[s]:
                    g = groups[m,s,str(b)]
                    p = sum(passes(r,c) for r in g)
                    if p >= n:
                        cell = str(b)
                        count = str(p)
                        nodes = "%.4g ± %.3g" % pair(g,"nodes")
                        break
                require(str(locks.pop((m,s,c,n))) == cell, (m,s,c,n,cell))
                lines.append(f"|{METHODS[m]}|{c}|{s}|{n}/5|{cell}|{nodes}|{count}|")
                if n==4:
                    values[m].append(cell if cell=="UNMET" else f"{cell}\n{nodes}")
    require(not locks, locks)
    return grid(title+" · First cap with ≥4 passes and realized nodes ± SD",methods,
                [f"{c.title()}\n{s.title()}" for s,c in columns],values)


def routes(title, methods, groups, regression, lines):
    keys = [("native",""),("ridge",""),("depth","unrestricted"),("reconstruction","")]
    metric = "nmse" if regression else "agreement"
    values = {}
    for m in methods:
        values[m] = [("%.3g ± %.3g" if regression else "%.2f ± %.2f") % pair(groups[m,*k],metric)
                     if (m,*k) in groups else "N/A" for k in keys]
    for c in (["regression"] if regression else ["behavioral","strict"]):
        counts = [f"{METHODS[m]} {sum(passes(r,c) for r in groups[m,'ridge',''])}/5" for m in methods]
        lines.append(f"\nAffine {c} passes — "+", ".join(counts)+".")
    return grid(title+" · "+LABELS[metric]+" ± SD",methods,
                ["Native","Affine ridge","Unrestricted\nCART","Reconstruction\n+ teacher"],values)


def comparisons(methods, groups, criteria, lines):
    lines.extend(["", "### Matched caps and timing", "",
                  "Wins count caps with lower mean teacher NMSE than RAW over five paired replicas. "
                  "Both sweeps include unrestricted fits. Caps are correlated and these counts are descriptive. "
                  "Timing uses unrestricted depth, in µs per example for batches of 256 on one CPU thread. "
                  "Each replica contributes its warmed median. Cached timing excludes encoding.", "",
                  "|Method|Wins / 26|Teacher|Cached|Full|Lazy|Full bytes / teacher|",
                  "|---|---|---|---|---|---|---|"])
    for m in methods:
        wins = sum(pair(groups[m,s,str(b)],"nmse")[0] < pair(groups["raw",s,str(b)],"nmse")[0]
                   for s in BUDGETS for b in BUDGETS[s])
        g = groups[m,"depth","unrestricted"]
        stats = ["%.3g ± %.3g"%pair(g,k) if all(r.get(k) for r in g) else "N/A"
                 for k in ("teacher_us","cached_us","full_us","lazy_us")]
        stats.append("N/A" if m=="oracle" else "%.3g ± %.3g"%pair(g,"storage"))
        lines.append("|"+METHODS[m]+"|"+("—" if m=="raw" else str(wins))+"|"+"|".join(stats)+"|")
    lines.extend(["", "|Encoder|Target activity|Active features ± SD|Dead fraction ± SD|",
                  "|---|---|---|---|"])
    for m in methods:
        if m in ("raw","oracle"):
            continue
        g = groups[m,"depth","unrestricted"]
        targets = ", ".join(sorted({r["requested"] for r in g}))
        active = "%.2f ± %.2f" % pair(g,"activity")
        dead = "%.3f ± %.3f" % pair(g,"dead_fraction")
        lines.append(f"|{METHODS[m]}|{targets}|{active}|{dead}|")
    for c in criteria:
        affine_only = [METHODS[m] for m in methods if sum(passes(r,c) for r in groups[m,"ridge",""]) >= 4
                       and all(sum(passes(r,c) for r in groups[m,s,str(b)]) < 4
                               for s in BUDGETS for b in BUDGETS[s])]
        lines.append(f"\nAffine reached {c} reliability while all CART caps missed it for "
                     + (", ".join(affine_only) or "no representation") + ".")


def report(raw: Path, dest: Path):
    with (raw/"metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    locks = json.loads((raw/"validation_locks.json").read_text())
    require({r["task"] for r in rows}==set(TASKS)=={r["task"] for r in locks}, "Cohort mismatch")
    figures = dest/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    if raw.resolve()!=dest.resolve():
        shutil.copyfile(raw/"metrics.csv",dest/"metrics.csv")
    lines = ["# CART on minimal teachers", "",
             "Can a smaller tree reproduce a frozen teacher after encoding its input? "
             "We fit one vector regression tree to FIT logits or continuous outputs. "
             "SELECT chooses dictionaries. All comparisons use STUDENT_VAL. TEST remains sealed.", "",
             "Each point pairs the same cap across five teacher replicas with paired dictionary seeds. "
             "Curves follow cap order. Horizontal and vertical bars give sample SD around each axis mean. "
             "Dashed horizontal lines give the teacher reference. Task accuracy and agreement are percentages. "
             "NMSE uses teacher-output variance on FIT for fidelity. Storage ratios use per-replica bytes. "
             "Dense encoding, path decisions and measured latency are separate costs. "
             "Timing compares this NumPy float64 accumulation and float32 deployment gate against a "
             "float32 PyTorch teacher. It is implementation-specific. Storage includes the serialized "
             "tree plus float32 encoder weights, biases, input center and cutoff. Teacher storage counts "
             "float32 parameters. CART uses squared error, best splits, all coordinates, minimum leaf size one "
             "and no pruning. The two unrestricted fits repeat the same setting.", "",
             "Behavioral success needs at most 0.5 percentage points of accuracy loss and at least 99% agreement. "
             "Strict success also needs teacher NMSE ≤ 0.01. Regression requires that NMSE bound and ground-truth "
             "NMSE within 0.001 above the teacher. UNMET means no tested common cap qualifies. "
             "N/A indicates an unavailable measurement. The smallest cap need not minimize deployed bytes.", "",
             "JOINT uses probabilities for classification and continuous outputs for regression. "
             "JOINT_logits uses logits and applies only to classification. Reconstruction retains the teacher. "
             "The clause oracle uses privileged features and has no deployment cost estimate. Storage and byte axes are logarithmic above 0.1× and 1 byte respectively. Activity targets do not guarantee equal achieved sparsity. "
             "Historical wider teachers and data protocols differ. Validation selection limits generalization claims. "
             "Keep these choices frozen for future joint evaluation.", ""]
    with plt.style.context(STYLE):
        for task,name in TASKS.items():
            regression = task=="absolute"
            criteria = ["regression"] if regression else ["behavioral","strict"]
            title = name+(" · Exploratory" if "exactly-one" in task else " · Qualified")
            lines.extend(["", "## "+title])
            methods,groups = collect(rows,task)
            subset = [r for r in locks if r["task"]==task]
            frozen = {(r["method"],r["sweep"],r["criterion"],int(r["required"])):r["budget"]
                      for r in subset}
            require(len(subset)==len(frozen), "Duplicate lock")
            comparisons(methods,groups,criteria,lines)
            kinds = ["ground","nmse"] if regression else ["accuracy","agreement"]
            for kind in ["smallest","routes",*kinds,"rmse","storage","cost"]:
                if kind=="smallest":
                    fig = smallest(title,methods,groups,criteria,frozen,lines)
                elif kind=="routes":
                    fig = routes(title,methods,groups,regression,lines)
                else:
                    fig = curves(title,methods,groups,kind,regression)
                stem = f"{task}-{kind}"
                for fmt in ("png","pdf"):
                    fig.savefig(figures/f"{stem}.{fmt}",dpi=300)
                plt.close(fig)
                lines.extend(["",f"![{name} · {kind}](figures/{stem}.png) · [PDF](figures/{stem}.pdf)"])
    (dest/"SUMMARY.md").write_text("\n".join(lines)+"\n")
