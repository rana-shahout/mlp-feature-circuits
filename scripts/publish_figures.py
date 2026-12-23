"""Verify an ORCD report, then publish only its managed gallery to origin/main."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/rana-shahout/mlp-feature-circuits"
BOOKMARK = URL + "/tree/main/figures"
FINAL = "direction1/cart-final"
VECTOR = "direction1/cart-vector-majority"
LOCAL = "direction2/local-replacement"
CLASS = (
    "JOINT reconstructs the selected input and predicts teacher probabilities "
    "(softmax of the final logits at temperature 1). JOINT_logits reconstructs the same input "
    "and predicts the logits directly. Each uses two affine heads on one code. "
    "CART always predicts logits. Accuracy uses true labels. Agreement uses the teacher’s class."
)
CART = (
    "**x** is the raw input. **h1** is the frozen first layer’s output after ReLU. "
    "Raw CART splits on that site directly. The other trees use only dictionary codes. "
    "SAE reconstructs the site, TC predicts the final untransformed teacher output, "
    "and output-aware SAE also penalizes output error through the remaining teacher. "
    "Deployment at h1 retains the teacher prefix. Node counts exclude feature extraction.\n\n"
    "NMSE divides mean squared output error by the mean coordinate variance of the target on FIT. "
    "Depth caps and leaf limits are independent sweeps. ∞ means unrestricted."
)


def panels(task, metric):
    return {
        "depth-" + task: metric + " by permitted depth",
        "depth-nmse": "Teacher NMSE by permitted depth",
        "realized-depth-performance": metric + " by realized depth",
        "depth-nodes": "Total nodes by permitted depth",
        "nodes-" + task: metric + " by actual nodes in the leaf sweep",
        "nodes-nmse": "Teacher NMSE by actual nodes in the leaf sweep",
    }


@dataclass(frozen=True)
class Study:
    protocol: str
    branch: str
    title: str
    datasets: str
    code: str
    description: str
    captions: dict


DECODER = "direction1/decoder-check"
MLP = "direction1/feature-mlp-distillation"
TREES = "direction1/tree-readouts"
TREE_DATA = ("dnf", "mnist", "recursive-majority", "majority-t4", "absolute-value")
TREE_FILES = ("metrics.csv", "aggregates.csv", "choices.json", "thresholds.csv", "references.csv",
              "reference-aggregates.csv", "trials.json", "source-manifest.json", "paired.csv", "heatmaps.csv")
SDV1 = "direction1/sdv1-transformer-raw"
VR1 = "direction1/vr1-verification-reuse"
SD14 = "direction1/sd14-layer-width-scoring"
SD13 = "direction1/sd13-layer13-candidate-scoring"
SD12 = "direction1/sd12-layer13-candidate-trees"
SD11 = "direction1/sd11-layer13-temporal-history"
SD1 = "direction1/sd1-layer13-token-trees"
LOCAL13 = "direction1/transformer-local-mlp-l13"
FEATURES = "direction1/transformer-feature-scaling"
SCALING = "direction1/transformer-data-scaling"
EXIT = "direction1/transformer-mlp-trees-v1"
FULL = "direction1/full-cost"
PAIRED = "direction1/paired-readouts"
BUDGETED = "direction1/budgeted-encoders"
VALIDATION = "direction1/majority-training-validation"
MAJORITY = "direction1/majority-controls"
ENSEMBLES = "direction1/minimal-teachers-ensembles"
MIN_CART = "direction1/minimal-teachers-cart"
MINIMAL = "direction1/minimal-teachers"
MIN_TASKS = ("or","exactly-one","overlap-or","overlap-exactly-one","mnist","majority-t2","majority-t4","absolute")
STUDIES = {
    SDV1: Study("sdv1-transformer-raw","main","Can drafter activations identify incorrect proposals?",
        "TinyStories · SmolLM2-135M drafts, SmolLM2-1.7B accepts or corrects","direction1/sdv1/report.py",
        "Greedy drafts of up to four tokens. Token metrics include the first mismatch. "
        "Thresholds target 95% retention on separate calibration documents. Fixed rounds give offline diagnostics only.",
        {"agreement":"Ungated agreement and accepted length","filtering":"Direct verification at high retention"}),
    VR1: Study("vr1-verification-reuse","main","Can one frozen layer 13 representation serve several binary programs?",
        "SmolLM2-135M · TinyStories · Historical FIT documents","direction1/vr1/report.py",
        "Exploratory pilot on three document-disjoint subsets. Each point summarizes five paired seeds. "
        "The verification cutoff targets 90% recall on tune. Reuse accuracy gives equal weight to four cells.",
        {"verifier":"Dedicated verification of the first draft","reuse":"Three new programs on each frozen representation"}),
    SD14: Study("sd14-layer-width-scoring","main","Where do features simplify candidate scoring?",
        "Frozen SmolLM2-135M · TinyStories · Independent activation sites","direction1/sd14/report.py",
        "Targets are 53% greedy agreement and 74% precision when forwarding half the original drafts. "
        "Confirmation requires four of five paired fits at a common width. Screening uses one development seed.",
        {"reranking":"Greedy agreement by downstream width","verifier":"Precision at half forwarding by downstream width"}),
    SD13: Study("sd13-layer13-candidate-scoring","main","Can one scorer rank candidates and screen the original proposal?",
        "Frozen SmolLM2-135M · TinyStories · Layer 13","direction1/sd13/report.py",
        "Each scorer evaluates ten proposals. Five paired seeds share fresh validation stories. "
        "Offline agreement and precision measure different decisions. Dense verification remains necessary.",
        {"reranking":"Reranking agreement","verifier":"Screening precision and correct drafts lost",
         "paired":"Paired dictionary and candidate identity effects"}),
    SD12: Study("sd12-layer13-candidate-trees","main","Can layer 13 features select or screen a draft token?",
        "SmolLM2-135M · TinyStories · Offline greedy proposals","direction1/sd12/report.py",
        "Development compares nested token lists. Confirmation uses five paired fits on fresh stories. "
        "Precision is measured at equal forwarding rates. Every forwarded draft still requires dense verification.",
        {"coverage":"Candidate coverage and ranking on SCREEN",
         "reranking":"Locked reranking comparisons on fresh stories","verifier":"Verifier precision and correct proposals lost"}),
    SD11: Study("sd11-layer13-temporal-history","main","Does feature history help predict one unknown token?",
        "SmolLM2-135M · TinyStories · Layer 13","direction1/sd11/report.py",
        "Development screens six history lengths. Confirmation uses five paired fits on fresh stories. "
        "Agreement measures the dense greedy prediction after the known emission.",
        {"history-length":"Development agreement by history length",
         "comparisons":"Locked comparisons on fresh stories","corrections":"Changes relative to token history"}),
    SD1: Study("sd1-layer13-token-trees","main","Predicting one greedy token from layer 13",
        "SmolLM2-135M · TinyStories · Offline classification","direction1/sd1/report.py",
        "Direct prediction estimates the known greedy token. The primary task predicts the first unknown token "
        "after that emission. Screening uses one seed. Confirmation shows sample SD across five paired fits "
        "on common validation stories. Repeated frequency estimates are deterministic.",
        {"tree-size":"Development agreement by realized tree size",
         "comparisons":"Locked comparisons on fresh stories","coverage":"Top-one agreement and top-five coverage"}),
    LOCAL13: Study("transformer-local-mlp-l13","main","Replacing SmolLM2’s layer 13 MLP",
        "TinyStories · Zero-based layer 13 only","direction1/local13/report.py",
        "All predictors estimate the original 576-dimensional MLP output before residual addition. "
        "Validation uses 3,125 fresh stories. Error bars show sample SD across five paired seeds. "
        "CART uses the same 8,192 FIT positions across representations. The example uses the first seed.",
        {"feature-quality":"Linear reconstruction of the write",
         "decision-trees":"Vector CART by realized size","small-mlps":"ReLU readouts by hidden width",
         "replacement":"Next-token accuracy after replacement","tree-trace":"An eight-leaf TC tree and a real decision path",
         "feature-table":"Five local TC features and ablations"}),

    FEATURES: Study("transformer-feature-scaling","main","Rank, feature width and transfer",
        "SmolLM2-135M on TinyStories","direction1/features/report.py",
        "All layers predict the next observed token across 49,152 classes. "
        "Screening uses one seed at 100k targets per stage. Confirmation uses five paired seeds at 500k. "
        "Error bars show sample SD. Validation uses fresh documents. TEST stayed sealed.",
        {"overview":"Matched comparisons across layers",
         **{f"layer-{i:02d}":f"Layer {i} · Width and transfer" for i in range(30)}}),
    SCALING: Study("transformer-data-scaling","main","Data scaling across 30 layers",
        "SmolLM2-135M on TinyStories","direction1/scaling/report.py",
        "Each layer predicts the actual next token across 49,152 classes. "
        "Five paired fits per setting compare random windows, story openings and matched histories. "
        "The full transformer reference uses the same validation targets. TEST stayed sealed.",
        {"overview":"Direct affine advantage across layers",
         **{f"layer-{i:02d}":f"Layer {i} · Scaling and optimization" for i in range(30)}}),
    EXIT: Study("transformer-mlp-trees-v1","main","True next-token exits across 30 layers",
        "SmolLM2-135M on TinyStories","direction1/exit6/report.py",
        "The actual normalized MLP input predicts the next observed token among 49,152 classes. "
        "One common setting must reach full accuracy minus 1, 2 or 5 points on four seeds. "
        "Fixed panels use dense width 32, hidden width 32 and 64-leaf CART unless varied. "
        "Latency is a batch-one microbenchmark on a single sequence. TEST stayed sealed.",
        dict(zip(("layer-accuracy","feature-mlp","tree-size","mlp-width","matched-architecture",
                  "total-cost","linear-nonlinear","coverage","latency","breakdown"),
                 ("Next-token accuracy","Paired difference from direct MLP","CART size",
                  "Hidden width","Paired difference from joint fit","Complete cost",
                  "Affine versus nonlinear","Vocabulary coverage","Complete latency","Cost components")))),
    FULL: Study("full-cost","main","Full inference cost and joint training",
        "Recursive Majority T2","direction1/fullcost/report.py",
        "Ground truth on reused STUDENT_VAL. Four of five at 99% qualifies. "
        "Dense MACs include all encoder rows. Timing includes deployment gates. "
        "Historical RAW used FIT only. Joint controls also received TRAIN.",
        dict(zip(("accuracy-macs","breakdown","matched-raw","end-to-end","latency","parameters"),
                 ("Accuracy versus dense MACs","Cost breakdown","Matched RAW budgets",
                  "Joint training","Complete latency","Deployed parameters")))),
    PAIRED: Study("paired-readouts","main","Feature quality and downstream program size",
        "Recursive Majority T2","direction1/paired/report.py",
        "True labels only. Encoders stay frozen. FIT trains readouts, TUNE selects checkpoints, "
        "WIDTH screens widths and reused STUDENT_VAL assesses five paired confirmations. "
        "A common setting needs four successes. Unmet sizes remain missing. Width 512 is diagnostic. "
        "Program complexity excludes feature extraction. Associations are exploratory.",
        {kind:kind.replace("-", " ").title() for kind in (
            "mlp-width","cart-nodes","cart-depth","minimum-mlp","minimum-cart","families",
            "recovery-mlp","recovery-cart","linear-size","encoder-width","matched-random","summary")}),
    BUDGETED: Study("budgeted-encoders", "main", "Budgeted feature extraction",
        "Recursive Majority T2", "direction1/budgeted/report.py",
        "Ground truth only. SAE reconstructs inputs, TC predicts labels and JOINT does both. "
        "Training and checkpoint selection use TRAIN and SELECT. Linear fits use FIT and TUNE. "
        "WIDTH assessment requires one route passing 99% on four of five seeds. "
        "Width 512 is diagnostic. Oracle recovery alone cannot establish computational savings.",
        {kind: kind.replace("-", " ").title() for kind in (
            "linear-width","linear-budget","native-fresh","l1-recovery","l2-recovery",
            "alignment","reconstruction","activity","dead-features","summary")}),
    VALIDATION: Study("majority-training-validation", "main", "Training and width validation",
        "Recursive Majority T2", "direction1/majority_validation/report.py",
        "Ground truth only. Matched RAW and Oracle L1 fits require four of five fresh seeds. "
        "RAW perfection is validation only. L1 perfection includes all 512 inputs. "
        "The historical width 43 came from seven deletions and refits. Phase 2 used shorter scratch training.",
        {kind: kind.replace("-", " ").title() for kind in (
            "accuracy-width","convergence","minimum-width","exact-controls","raw-discrepancy")}),
    MAJORITY: Study("majority-controls", "main", "Controlled feature quality",
        "Recursive Majority T2", "direction1/majority_controls/report.py",
        "A predicts ground truth. B reproduces frozen teacher logits. STUDENT_VAL is reused. "
        "Misaligned curves average five fixed groupings within replica. Tables retain each grouping. "
        "Oracle L1 uses nine majority gates and L2 uses twelve. Full latency includes extraction. "
        "Minima require four of five passes at a common setting. Exact oracle results require exhaustive accuracy.",
        {kind: kind.replace("-", " ").title() for kind in (
            "mlp-accuracy","mlp-agreement","mlp-nmse","cart-accuracy","cart-agreement",
            "forest-accuracy","forest-agreement","cost-accuracy","cost-agreement","minimum-a",
            "minimum-b","readouts-a","readouts-b","ceilings","floor","deep-accuracy","deep-agreement")}),
    ENSEMBLES: Study("minimal-teachers-ensembles-v1", "main", "Ensembles on minimal teachers",
        "DNF, MNIST, recursive majority and absolute value",
        "direction1/minimal_ensembles/report.py",
        "STUDENT_VAL only. Both exactly-one tasks are exploratory. Total leaf budgets apply across "
        "all trees. Compare at the same cap. Full latency includes dense extraction and aggregation. "
        "CART and linear references reuse Phase 1.5. A fixed ridge miss cannot rule out linear solutions.",
        {f"{task}-{kind}": task + " · " + kind for task in MIN_TASKS
         for kind in ("task","agreement","error","task-cost","error-cost","smallest","readouts")
         if task != "absolute" or kind != "agreement"}),
    MIN_CART: Study("minimal-teachers-cart-v1", "main", "CART on minimal teachers",
        "Signed and higher-overlap DNF, MNIST, majority T2/T4 and absolute value",
        "direction1/minimal_cart/report.py",
        "STUDENT_VAL only. Both exactly-one cohorts are exploratory. Each curve point groups five "
        "paired replicas at the same requested cap. Depth and leaf limits were swept independently. "
        "CART predicts full teacher outputs. Reconstruction retains the original teacher. "
        "Tree size alone excludes encoder computation. UNMET means no tested budget passed.",
        {f"{task}-{kind}": task + " · " + kind for task in MIN_TASKS
         for kind in (("ground", "nmse") if task == "absolute" else ("accuracy", "agreement"))
         + ("rmse", "smallest", "routes", "storage", "cost")}),
    MINIMAL: Study("minimal-teachers-v1","main","Minimal teachers","Two signed formulas, MNIST, majority T2/T4 and absolute value",
        "direction1/minimal_teachers/report.py",
        "Width validation uses two screen seeds and five fresh paired confirmations. Points show measured widths. Bars show confirmation sample SD. The dotted line marks the retained width. A seed passes on or above the accuracy cutoff, or on or below 0.001 NMSE. Qualification requires four passes and a passing wide reference. Both exactly-one cohorts missed the floor. The T4 SD extends above 100%. The width-128 absolute-value SD extends below zero and is truncated on the log axis. Zero denotes affine. Decoder results use one separate development seed at x on SELECT. Reconstruction retains the teacher. N/A indicates an unavailable route.",
        {f"{task}-{kind}": task+" · "+kind for task in MIN_TASKS for kind in ("width","decoder")}),
    TREES: Study("tree-readouts-v1", "tree-readouts-v1", "Tree readouts", "DNF, MNIST, absolute value and majority T2/T4",
        "direction1/tree_readouts/presentation.py",
        "Validation-selected task performance and teacher-output RMSE.",
        {f"{d}-{metric}{site}": f"{d} · {metric}{site}" for d in TREE_DATA
         for metric in ("task", "rmse", "gap", "bytes", "nodes", "latency")
         for site in (("", "-x", "-h1") if metric in ("task", "rmse") else ("",))}),
    MLP: Study("feature-mlp-distillation-v1", "main", "Frozen features and small MLPs",
        "DNF, MNIST and recursive majority (T4)", "direction1/feature_distillation/presentation.py",
        "Task accuracy and teacher-logit RMSE by architecture.",
        {f"{d}-{site}": f"{d} · {site} · accuracy and logit RMSE"
         for d in ("dnf", "mnist", "recursive-majority") for site in ("x", "h1")}),
    DECODER: Study("decoder-check-v1","main","Decoder versus CART","DNF, MNIST, absolute value and recursive majority",
        "direction1/cart/decoder_check.py",
        "Native heads use the trained affine map. Reconstruction keeps the teacher suffix. Absolute JOINT regresses continuous teacher outputs. Function error uses |x|. For classification, "+CLASS+" "+CART,
        {d:d+" · native head, reconstruction and selected CART" for d in ("dnf","mnist","absolute-value","recursive-majority")}),
    FINAL: Study(
        "cart-joint-final-v1", "main", "Final-output CART", "Signed DNF and MNIST",
        "direction1/cart/joint_report.py", CLASS + "\n\n" + CART,
        panels("accuracy", "Task accuracy"),
    ),
    VECTOR: Study(
        "cart-vector-majority-v1", "main", "Vector regression and majority CART",
        "Absolute value and recursive majority", "direction1/cart/vector_report.py",
        "For **absolute value**, JOINT reconstructs the site and predicts the continuous "
        "64-coordinate teacher output. The output activation is identity, so there is one JOINT. "
        "Function NMSE uses |x| as the target. Teacher NMSE uses the frozen MLP. "
        "Forest curves use 8, 32 and 128 trees. Nodes and split tests sum over all trees.\n\n"
        "For **recursive majority**, " + CLASS + " Each replica has its own teacher.\n\n" + CART,
        {"absolute-value-" + k: "Absolute value · " + v for k, v in panels("function-nmse", "Function NMSE").items()}
        | {"recursive-majority-" + k: "Recursive majority · " + v for k, v in panels("accuracy", "Task accuracy").items()}
        | {f"absolute-forest-{x}-{y}": f"Absolute value · CART and forests · {metric} by {axis}"
           for x, axis in [("nodes", "total nodes"), ("comparisons-mean", "mean split tests per input")]
           for y, metric in [("nmse", "teacher NMSE"), ("function-nmse", "function NMSE")]},
    ),
    LOCAL: Study(
        "dnf-joint-variants", "dnf-local-replacement", "Local replacement", "Signed DNF",
        "direction2/dnf_joint/report.py",
        "The dictionary reads raw **x**. SAE and the JOINT variants reconstruct x, then the frozen "
        "first affine layer and ReLU produce **h1** for the original output layer. "
        "JOINT_pre additionally predicts signed first-layer preactivations, JOINT_post predicts h1, "
        "and JOINT_three predicts both in parallel with half weight each. "
        "TC predicts h1 directly and has one checkpoint per seed.\n\n"
        "The horizontal axis measures certified zeros in the induced first-layer matrix. "
        "Clause recovery averages held-out correlations over 12 clauses with feature matches fixed "
        "on SELECT. Accuracy uses DNF labels. F is one minus squared intervention response error "
        "divided by teacher response energy across clause-changing and control pairs.",
        {"01-interpretability": "Mean held-out clause correlation",
         "02-accuracy": "DNF test accuracy", "03-faithfulness": "Intervention response score F"},
    ),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def git(repo, *args, data=None, **env):
    return subprocess.check_output(["git", *args], cwd=repo, env=dict(os.environ, **env), input=data)


def git_text(repo, *args, **kwargs):
    return git(repo, *args, **kwargs).decode().strip()


def created(run):
    stamp, uid = run.split("-", 1)
    require(str(uuid.UUID(uid)) == uid, "Bad run UUID")
    return datetime.strptime(stamp, "%Y%m%dt%H%M%Sz").replace(tzinfo=timezone.utc)


def jobs(meta, local, vector=False, diagnostic=False, mlp=False, trees=False):
    """Collectors are consumers. Require every upstream task including the report."""
    if local:
        ids = meta["slurm_job_ids"]
        expected = {ids["fit"] + "_" + str(i) for i in range(25)} | {ids["evaluate"], ids["report"]}
        records = meta["accounting"]
    else:
        stages = {j["stage"]: j for j in meta["jobs"]}
        required = {"audit", "pilot", "train", "inventory", "seal", "prepare", "test", "report"}
        required |= {"base", "cache", "profile", "forest", "refine", "extra", "verify"} if vector else {"fit"}
        if mlp:
            sizes = dict(audit=1,pilot=1,pilot_cpu=1,dev_dict=12,dev_cache=6,screen=36,shortlist=1,
                         eval_dict=30,eval_cache=30,fit=70,lock=1,test_banks=1,test=30,report=1)
            required = set(sizes)
            require(all(stages[k]["count"] == n for k,n in sizes.items()), "Partial MLP grid")
        if trees:
            sizes = dict(index=1, audit=58, pilot=1, screen=58, fit=58, test=58, report=1)
            required = set(sizes)
            require(all(stages[k]["count"] == n for k, n in sizes.items()), "Partial tree grid")
        if diagnostic:
            required = {"audit","evaluate","report"}
            require(stages["evaluate"]["count"]==46,"Missing evaluations")
        require(required <= stages.keys(), "Missing required stage")
        expected = set()
        for name in required:
            j = stages[name]
            require(j["id"] in meta["slurm_job_ids"] and j["count"] > 0, "Invalid job registration")
            expected.update(str(j["id"]) + (f"_{i}" if j["count"] > 1 else "") for i in range(j["count"]))
        records = meta["slurm_records"]
    states = {row.split("|")[0]: row.split("|") for row in records}
    for task in expected:
        require(states.get(task, [])[2:4] == ["COMPLETED", "0:0"], f"Unverified Slurm task {task}")
    if not local:
        return datetime.fromisoformat(states[str(stages["report"]["id"])][7]).replace(tzinfo=timezone.utc).isoformat()
    return meta["completed_at_utc"]


def check_images(bundle, replay, study):
    images = {}
    summary = (bundle / "SUMMARY.md").read_text()
    for link in re.findall(r"\]\(([^)]+)\)", summary):
        require(not link.startswith("/") and (bundle / link).is_file(), f"Broken report link {link}")
    for stem in study.captions:
        name = stem + ".png"
        source = bundle / "figures" / name
        pdf = source.with_suffix(".pdf")
        for path in (source, pdf):
            require(path.is_file() and not path.is_symlink() and f"(figures/{path.name})" in summary,
                    f"Missing regular report figure {path.name}")
        require(pdf.read_bytes().startswith(b"%PDF-"), "Invalid PDF")
        with Image.open(source, formats=["PNG"]) as image, Image.open(replay / "figures" / name) as expected:
            require(image.size == expected.size and min(image.size) >= 900 and image.n_frames == 1, name)
            require(abs(image.info["dpi"][0] - 300) < 1, "Unexpected source resolution")
            require(not ImageChops.difference(image.convert("RGBA"), expected.convert("RGBA")).getbbox(alpha_only=False),
                    f"Image disagrees with replayed metrics: {name}")
            # Strip metadata. Resize only oversized renders, then encode as lossless PNG.
            rgb = Image.new("RGB", image.size, "white")
            rgb.paste(image, mask=image.convert("RGBA").getchannel("A"))
            rgb.thumbnail((2200, 2900), Image.Resampling.LANCZOS)
            target = replay / name
            rgb.save(target, optimize=True)
            images[name] = target.read_bytes()
    return images


def verify(key, bundle, finalize, legacy=False):
    study = STUDIES[key]
    if legacy:
        from dataclasses import replace as variant
        require(key in (MLP, TREES), "Unknown legacy report")
        names = TREE_DATA if key == TREES else ("accuracy-g", "nmse-g", "nmse-total")
        study = variant(study, code=study.code.replace("presentation.py", "report.py"),
                        captions=dict.fromkeys(names))
    meta = read(bundle / "metadata.json")
    pool = Path(os.environ["MLP_POOL_ROOT"]) / "results"
    relative = Path(key.split("/")[0]) / study.protocol / bundle.name
    require(bundle == (pool / relative).resolve() and not (pool / relative).is_symlink(), "Wrong study bundle")
    raw = Path(meta["raw"])
    require(raw.resolve() == (Path(os.environ["MLP_RUNS"]) / relative).resolve(), "Wrong raw run")
    require((bundle / "logs").is_dir() and not (bundle / "figures").is_symlink(), "Invalid bundle")
    require(meta["status"] == "completed" or (finalize and meta["status"] in ("running", "incomplete")),
            "Incomplete publication")
    if not finalize:
        require(meta.get("summary_validated_at_utc") and meta.get("completed_at_utc"), "Unreviewed report")
    local = key == LOCAL
    registration = read(raw / ("registration.json" if local else "manifest.json"))
    require(Path(registration["bundle"]).resolve() == bundle, "Registration mismatch")
    code = meta["git_commit"]
    require(re.fullmatch("[0-9a-f]{40}", code), "Invalid commit")
    branch = meta.get("source_branch", study.branch)
    require(branch == study.branch, "Unexpected source branch")
    git(ROOT, "merge-base", "--is-ancestor", code, "origin/" + branch)
    config = f"configs/framework/{study.protocol}.yaml"
    frozen = git(ROOT, "show", code + ":" + config)
    require(frozen == (bundle / "config.yaml").read_bytes() == (raw / "config.yaml").read_bytes()
            and sha(frozen) == meta["config_sha256"], "Configuration mismatch")
    plan = yaml.safe_load(frozen)
    require(plan["protocol"] == study.protocol, "Wrong protocol")
    if local:
        require(meta["protocol"] == registration["protocol"] == study.protocol and meta["seeds"] == plan["seeds"],
                "Local identity mismatch")
    else:
        require(registration["git_commit"] == code and meta["run_id"] == registration["run_id"] == bundle.name,
                "Incorrect generating commit or run")
        if key == MLP:
            require(all(meta["seeds"][k] == plan[k] for k in ("students","dictionaries","majority_teachers","majority_dictionaries")), "MLP pairing")
        elif key == TREES:
            require(meta["seeds"] == plan["seeds"] and registration["source_branch"] == branch, "Tree pairing")
        elif key != DECODER:
            require(meta["seeds"] == dict(cart=plan["cart_seeds"], dictionary=plan["dictionary_seeds"]),
                "Seed mismatch")
        require(not read(bundle / "failures.json"), "Recorded failures")
    start = created(bundle.name)
    end = jobs(meta, local, key == VECTOR, key == DECODER, key == MLP, key == TREES)
    completed = meta.get("completed_at_utc") or end
    require(datetime.fromisoformat(completed) >= start, "Invalid completion date")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        with subprocess.Popen(["git", "archive", code, "src", "configs"], cwd=ROOT, stdout=subprocess.PIPE) as archive:
            subprocess.run(["tar", "xf", "-", "-C", tmp], stdin=archive.stdout, check=True)
            require(archive.wait() == 0, "Cannot restore generating code")
        for path in ("src/framework/" + study.code, config):
            require((raw / "code" / path).read_bytes() == (dest / path).read_bytes(),
                    f"Generating snapshot differs from {code} at {path}")
        # Run the pinned report readers and renderers in isolation. Never write into the source bundle.
        subprocess.run([sys.executable, ROOT / "scripts/gallery_replay.py", bundle, raw, dest], cwd=tmp,
                       env=dict(os.environ, PYTHONPATH=tmp, MPLBACKEND="Agg", MPLCONFIGDIR=tmp, XDG_CACHE_HOME=tmp),
                       check=True)
        images = check_images(bundle, dest, study)
    return meta, completed, images


MARK = "<!-- managed-research-gallery "
TOP = "figures/README.md"


def verify_presentation(bundle, meta, finalize, key=MLP):
    """Verify both snapshots. Use original registration time for gallery freshness."""
    study = STUDIES[key]
    require(key in (MLP, TREES), "Unknown presentation")
    root = Path(os.environ["MLP_POOL_ROOT"]) / "results" / "direction1" / study.protocol
    raw = Path(os.environ["MLP_RUNS"]) / "direction1" / study.protocol / bundle.name
    source = root / meta["source_run"]
    require(source.parent == root and source.name != bundle.name, "Invalid training source")
    created(source.name)
    require(bundle == (root / bundle.name).resolve() and raw == Path(meta["raw"]), "Wrong report")
    require(meta["status"] == "completed" or (finalize and meta["status"] == "incomplete"),
            "Report generation incomplete")
    require(meta["render_exit"] == 0 and (bundle / "logs/render.log").is_file(), "Failed rendering")
    registration = read(raw / "manifest.json")
    require(all(meta[k] == v for k, v in registration.items() if k != "status")
            and registration["run_id"] == bundle.name and Path(registration["bundle"]).resolve() == bundle,
            "Report registration mismatch")
    training, _, _ = verify(key, source.resolve(), False, legacy=True)
    require(meta["training_commit"] == training["git_commit"] and meta["seeds"] == training["seeds"]
            and meta["config_sha256"] == training["config_sha256"]
            and (bundle / "config.yaml").read_bytes() == (source / "config.yaml").read_bytes()
            == (raw / "config.yaml").read_bytes(), "Training source mismatch")
    code = meta["git_commit"]
    require(re.fullmatch("[0-9a-f]{40}", code) and meta["source_branch"] == study.branch, "Invalid plot commit")
    git(ROOT, "merge-base", "--is-ancestor", code, "origin/" + study.branch)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        archive = git(ROOT, "archive", code, "src", "scripts", "configs", ".agents/skills/research-figures/assets/research.mplstyle")
        require(sha(archive) == meta["snapshot"] == sha((raw/"code.tar").read_bytes()), "Plot snapshot changed")
        subprocess.run(["tar", "xf", "-", "-C", tmp], input=archive, check=True)
        module = "tree_readouts" if key == TREES else "feature_distillation"
        subprocess.run([sys.executable, "-c",
                        f"from src.framework.direction1.{module}.presentation import report, Path;"
                        "import sys;report(Path(sys.argv[1]),Path.cwd())", source], cwd=tmp,
                       env=dict(os.environ, PYTHONPATH=tmp, MPLBACKEND="Agg", MPLCONFIGDIR=tmp, XDG_CACHE_HOME=tmp),
                       check=True)
        files = TREE_FILES if key == TREES else (
            "metrics.csv", "aggregates.csv", "choices.json", "seal.json", "shortlist.json",
            "source-manifest.json", "smallest.csv", "latency.csv")
        for name in ("SUMMARY.md", "gallery.md", "provenance.json", *files):
            require((bundle/name).read_bytes() == (dest/name).read_bytes(), "Derived report mismatch " + name)
        images = check_images(bundle, dest, study)
        body = (dest / "gallery.md").read_text()
        require(set(re.findall(r"\]\(([^)]+)\)", body)) == set(images), "Gallery links disagree")
    return meta, meta.get("completed_at_utc") or meta["rendered_at_utc"], images, body


def page(key, info, body=None):
    study = STUDIES[key]
    commit = info["sha"]
    base = f"{URL}/blob/{commit}"
    lines = [
        f"# {study.title}", "", "[All studies](../../README.md)", "",
        f"**{study.datasets}** · Completed {info['date']} UTC · Five paired replicas · Mean ± sample SD",
        "", study.description, "",
        "These exploratory results use previously evaluated test data.", "",
        f"- Source run `{info['run']}` on `{study.branch}`",
        f"- [Generating commit]({URL}/commit/{commit}) `{commit}`",
        f"- [Configuration `{study.protocol}`]({base}/configs/framework/{study.protocol}.yaml) · "
        f"[Plot code]({base}/src/framework/{study.code})", "",
    ]
    if key in (MIN_CART, ENSEMBLES, MAJORITY, VALIDATION, BUDGETED, PAIRED, FULL, EXIT, SCALING, FEATURES, LOCAL13, SD1, SD11, SD12, SD13, SD14, VR1, SDV1):
        lines[8] = "TEST remains sealed for this study."
    if key == MAJORITY and "plot_commit" in info:
        plot = info["plot_commit"]
        lines[12] = lines[12].replace(f"{base}/src/", f"{URL}/blob/{plot}/src/")
        lines.insert(13, f"- [Latency panel spacing revision]({URL}/commit/{plot}) `{plot}`")
    if key == MINIMAL:
        lines[4] = f"**{study.datasets}** · Completed {info['date']} UTC"
        lines[8] = "TEST and held-out challenges remain sealed. The official MNIST test set has prior exposure."
    if body is not None:
        require(key in (MLP, TREES), "Unexpected report body")
        train = info["training_commit"]
        provenance = "<details><summary>Provenance</summary>" if key == MLP else "## Provenance"
        lines = lines[:5] + ["", body, "", provenance, "",
            f"- Training run `{info['source_run']}` on {study.branch} · [Training commit]({URL}/commit/{train}) `{train}`",
            f"- Report `{info['run']}` · [Plotting commit]({URL}/commit/{commit}) `{commit}`",
            f"- [Configuration]({URL}/blob/{train}/configs/framework/{study.protocol}.yaml) · "
            f"[Plot code]({base}/src/framework/{study.code})", ""]
        if key == MLP:
            lines += ["</details>", ""]
    for stem, caption in (() if body is not None else study.captions.items()):
        lines += [f"### {caption}", "", f"![{caption}]({stem}.png)", ""]
    lines += [MARK + json.dumps(info, sort_keys=True) + " -->", ""]
    return "\n".join(lines).encode()


def home(pages):
    lines = [
        "# Latest figures", "",
        "Open a study for plots, metric definitions, replica counts and the exact generating code. "
        "Full reports and vector PDFs remain on MIT ORCD.", "",
        "| Study | Datasets | Completed (UTC) | Status |", "| --- | --- | --- | --- |",
    ]
    for key, study in STUDIES.items():
        if key in pages:
            lines.append(f"| [{study.title}]({key}/) | {study.datasets} | {pages[key]['date']} | Completed |")
    return ("\n".join(lines) + "\n").encode()


def file_at(repo, rev, path):
    entry = git_text(repo, "ls-tree", rev, "--", path)
    if not entry:
        return None
    require(entry.startswith("100644 blob "), f"Refusing nonregular {path}")
    return git(repo, "show", rev + ":" + path)


def changes(repo, base, key, run, code, completed, images, presentation=None):
    """Plan the entire replacement before touching an index. Only prior owned PNGs can disappear."""
    study = STUDIES[key]
    require(set(images) == {stem + ".png" for stem in study.captions}, "Incomplete PNG allowlist")
    require(all(blob.startswith(b"\x89PNG\r\n\x1a\n") for blob in images.values()), "Expected PNG")
    pages = {}
    for other in STUDIES:
        data = file_at(repo, base, f"figures/{other}/README.md")
        if data is not None:
            marker = next((s for s in data.decode().splitlines() if s.startswith(MARK)), None)
            require(marker and marker.endswith(" -->"), f"Unmanaged README in {other}")
            pages[other] = json.loads(marker[len(MARK):-4])
    top = file_at(repo, base, TOP)
    require(top is None or top == home(pages), "Unmanaged edits in gallery index")
    old = pages.get(key)
    if old:
        require(old["protocol"] == study.protocol, "Unexpected gallery protocol")
        require((created(run), run) >= (created(old["run"]), old["run"]), "Stale report")
        require(run != old["run"] or code == old["sha"], "Generating commit changed")
        if presentation:
            source = presentation[0]
            require(created(source) >= created(old.get("source_run",old["run"])), "Stale training source")
    owned = old["images"] if old else {}
    folder = f"figures/{key}/"
    delta = {}
    for name in sorted(set(owned) | set(images)):
        require(re.fullmatch(r"[a-z0-9-]+\.png", name), "Invalid managed filename")
        before = file_at(repo, base, folder + name)
        if before is not None:
            require(name in owned and sha(before) == owned[name], f"Unmanaged or manually edited {name}")
        if before != images.get(name):
            delta[folder + name] = images.get(name)
    pages[key] = dict(protocol=study.protocol, run=run, sha=code, date=completed[:10],
                      images={name: sha(blob) for name, blob in images.items()})
    body = None
    if presentation:
        source, train, body = presentation
        if key == MAJORITY:
            pages[key].update(plot_commit=train)
        else:
            pages[key].update(source_run=source, training_commit=train)
    for path, blob in [(folder + "README.md", page(key, pages[key], body)), (TOP, home(pages))]:
        if file_at(repo, base, path) != blob:
            delta[path] = blob
    return delta


def fetch(repo):
    git(repo, "fetch", "--quiet", "--no-tags", "origin", "refs/heads/main")
    return git_text(repo, "rev-parse", "origin/main")


def push(repo, key, run, code, completed, images, presentation=None):
    common = Path(git_text(repo, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    with (common / "figure-publication.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for attempt in range(4):
            base = fetch(repo)
            delta = changes(repo, base, key, run, code, completed, images, presentation)
            if not delta:
                print(f"Already current at {base} · {BOOKMARK}")
                return base
            # An isolated index based on the remote tree keeps every user worktree untouched.
            env = dict(GIT_INDEX_FILE=str(Path(tmp) / str(attempt)))
            git(repo, "read-tree", base, **env)
            for path, blob in delta.items():
                if blob is None:
                    git(repo, "update-index", "--force-remove", "--", path, **env)
                else:
                    oid = git_text(repo, "hash-object", "-w", "--stdin", data=blob)
                    git(repo, "update-index", "--add", "--cacheinfo", "100644", oid, path, **env)
            tree = git_text(repo, "write-tree", **env)
            commit = git_text(repo, "commit-tree", tree, "-p", base, "-m", f"Publish {key} figures from {run}")
            touched = git_text(repo, "diff", "--no-renames", "--name-only", base, commit).splitlines()
            require(set(touched) == set(delta), "Unexpected staged paths")
            result = subprocess.run(["git", "push", "origin", f"{commit}:refs/heads/main"], cwd=repo)
            head = fetch(repo)
            if result.returncode and head == base:
                raise RuntimeError("Gallery push failed without concurrent changes")
            if subprocess.run(["git", "merge-base", "--is-ancestor", commit, head], cwd=repo).returncode:
                require(result.returncode and head != base, "Cannot verify pushed commit")
                continue
            require(not changes(repo, head, key, run, code, completed, images, presentation), "Remote content mismatch")
            print(f"Verified {commit} on main · {BOOKMARK}")
            return commit
    raise RuntimeError("Concurrent updates exhausted publication retries")


def replace(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.chmod(tmp.name, path.stat().st_mode & 0o777)
    os.replace(tmp.name, path)


def finish(bundle, meta, completed):
    """Finalize only after replay. Repeated publication leaves verified ORCD records alone."""
    root = bundle.parents[2]
    with (root / ".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read(bundle / "metadata.json")
        if current["status"] == "completed" and current.get("summary_validated_at_utc"):
            return
        require(current == meta, "Registration changed during review")
        index = root / "INDEX.md"
        lines = index.read_text().splitlines()
        rel = bundle.relative_to(root)
        i, = [i for i, line in enumerate(lines) if f"({rel}/metadata.json)" in line]
        lines[i] = (f"| [{bundle.name}]({rel}/metadata.json) | completed | [Summary]({rel}/SUMMARY.md) · "
                    f"[Figures]({rel}/figures/) · Verified five-replica report |")
        latest = root / "latest"
        require(latest.is_symlink() or not latest.exists(), "Unmanaged latest")
        candidate = (datetime.fromisoformat(completed), bundle.name, bundle)
        for path in root.glob("*/*/*/metadata.json"):
            data = read(path)
            if data.get("status") == "completed" and data.get("summary_validated_at_utc") and data.get("completed_at_utc"):
                candidate = max(candidate, (datetime.fromisoformat(data["completed_at_utc"]), path.parent.name, path.parent))
        target = candidate[-1]
        require((target / "SUMMARY.md").is_file(), "Missing latest summary")
        current.update(status="completed", completed_at_utc=completed,
                       summary_validated_at_utc=datetime.now(timezone.utc).isoformat(),
                       summary_sha256=sha((bundle / "SUMMARY.md").read_bytes()),
                       review="Replayed locked measurements and figure pixels. Checked seeds, links and Slurm tasks.")
        replace(bundle / "metadata.json", (json.dumps(current, indent=2) + "\n").encode())
        replace(index, ("\n".join(lines) + "\n").encode())
        if latest.resolve() != target:
            tmp = root / (".latest-" + str(uuid.uuid4()))
            tmp.symlink_to(target.relative_to(root))
            os.replace(tmp, latest)
        require(latest.resolve() == target, "Incorrect latest link")



def sd1_job_id(job_id, stage, index):
    """Use the individual Slurm accounting row for every SD1 array element."""
    return f"{job_id}_{index}" if stage in ("screen", "scale", "train", "tree") else job_id


def verify_minimal_cart(bundle, finalize, key=MIN_CART):
    study = STUDIES[key]
    ensembles = key in (ENSEMBLES, MAJORITY, VALIDATION, BUDGETED, PAIRED, FULL, EXIT, SCALING, FEATURES, LOCAL13, SD1, SD11, SD12, SD13, SD14)
    meta = read(bundle / "metadata.json")
    created(bundle.name)
    rel = Path("direction1") / study.protocol / bundle.name
    raw = Path(os.environ["MLP_RUNS"]) / rel
    require(bundle == (Path(os.environ["MLP_POOL_ROOT"]) / "results" / rel).resolve(), "Wrong location")
    registration = read(raw / "manifest.json")
    require(all(meta[k] == v for k, v in registration.items()) and meta["run_id"] == bundle.name
            and meta["source_branch"] == "main" and meta["protocol"] == study.protocol
            and Path(meta["raw"]) == raw and Path(meta["bundle"]) == bundle, "Incorrect registration")
    require(meta["status"] == "completed" or (finalize and meta["status"] == "incomplete"), "Incomplete")
    code = meta["git_commit"]
    git(ROOT, "merge-base", "--is-ancestor", code, "origin/main")
    config = git(ROOT, "show", code + ":configs/framework/" + study.protocol + ".yaml")
    require(config == (raw / "config.yaml").read_bytes() == (bundle / "config.yaml").read_bytes()
            and sha(config) == meta["config_sha256"], "Config changed")
    require(meta["seeds"] == ([716221,716227,716231,716237,716241] if key == SD14 else [715221,715227,715231,715237,715241] if key == SD13 else [714221,714227,714231,714237,714241] if key == SD12 else [713111,713117,713121,713127,713133] if key == SD11 else [71311,71317,71321,71327,71333] if key == SD1 else [621301,621311,621321,621329,621341] if key == LOCAL13 else [62101,62111,62121,62129,62141] if key == FEATURES else [61101,61111,61121,61129,61141] if key == SCALING else [96001,96013,96017,96043,96053] if key == EXIT else [91201,91207,91213,91219,91229] if key in (BUDGETED,PAIRED,FULL) else [89501,89503,89507,89509,89513] if key == VALIDATION
                              else [86029, 86037, 86041, 86057, 86069]), "Wrong paired seeds")
    records = {r.split("|")[0]: r.split("|") for r in meta["slurm_records"]}
    stages = (("train", range(40)), ("cart", range(40)), ("report", [0]))
    if ensembles:
        stages = (("verify", [0]), ("fit", range(80 if key == MAJORITY else 40)), ("report", [0]))
        if key == VALIDATION:
            stages = (("pilot",[0]), ("screen",[0]), ("confirm",range(5)), ("report",[0]))
            require(meta["full_gate"]["tree"] == meta["tree"], "Gate tree")
        if key == BUDGETED:
            stages = (("pilot",[0]), ("train",range(2)), ("assess",range(25)), ("report",[0]), ("matched",range(5)))
            require(meta["full_gate"]["tree"] == meta["tree"], "Gate tree")
        if key == PAIRED:
            stages = (("cpu",[0]),("pilot",[0]),("train",range(2)),("assess",range(179)),("report",[0]))
            require(meta["full_gate"]["tree"]==meta["tree"],"Gate tree")
        if key == FULL:
            stages = (("pilot",[0]),("train",range(5)),("cpu",[0]),("gpu",[0]),("report",[0]))
        if key in (EXIT, SCALING, FEATURES, LOCAL13, SD1, SD11, SD12, SD13, SD14):
            stages = (("pilot",[0]),("screen",range(10)),("lock",[0]),("confirm",range(30)),
                      ("timing",[0]),("report",[0]))
            if key == SD14:
                sites = read(raw/"lock.json")["sites"]
                require("13" in sites and len(set(sites))==len(sites) and set(sites)<={"13","19","24","29","final"}, "Site lock")
                stages = (("pilot",[0]),("capture",[0]),("heads",range(5)),("lock",[0]),
                          ("validate",[0]),("lists",range(5)),("train",range(5*len(sites))),("report",[0]))
            if key in (SD12, SD13):
                count = len(read(raw/"lock.json")["rounds"])
                require(count <= (1 if key == SD13 else 3) and meta["full_gate"]["tree"]==meta["tree"], "Round or gate mismatch")
                stages = (("pilot",[0]),("capture",[0]),("heads",[0]),
                          *((f"round{i}",[0]) for i in range(1,count+1)),
                          ("lock",[0]),("validate",[0]),("train",range(5)),("report",[0]))
            if key == SD11:
                count = len(read(raw/"lock.json")["rounds"])
                require(count <= 3, "Unexpected round count")
                stages = (("pilot",[0]),("ptree",[0]),("peval",[0]),("capture",[0]),
                          ("grid",range(6)),("heads",[0]),("controls",[0]),
                          *((f"round{i}",[0]) for i in range(1,count+1)),
                          ("lock",[0]),("validate",[0]),("train",range(5)),("tree",range(5)),("report",[0]))
            if key == SD1:
                stages = (("pilot",[0]),("ptree",[0]),("peval",[0]),("capture",[0]),
                          ("screen",range(3)),("scale",range(15)),("lock",[0]),("validate",[0]),
                          ("train",range(5)),("tree",range(15)),("report",[0]))
            if key == LOCAL13:
                stages = (("pilot",[0]),("ptree",[0]),("peval",[0]),("capture",[0]),
                          ("train",range(5)),("tree",range(5)),("lock",[0]),
                          ("assess",range(5)),("report",[0]))
            if key == FEATURES:
                stages = (("pilot",[0]),("screen",range(10)),("lock",[0]),
                          ("confirm",range(30)),("report",[0]))
            if key == SCALING:
                stages = (("pilot",[0]),("capture",range(10)),("screen",range(10)),
                          ("lock",[0]),("confirm",range(30)),("report",[0]))
            require(meta["full_gate"]["tree"]==meta["tree"],"Gate tree")
            first = meta["pilot_commit"]
            initial = git(ROOT,"archive",first,"src","configs","scripts",".agents/skills/research-figures")
            require(sha(initial)==meta["pilot_snapshot"]==sha((raw/"pilot-code.tar").read_bytes()),
                    "Pilot source drift")
        gate = meta["full_gate"]
        require(gate["sha"] == code and all(gate[k] == "PASS" for k in ("science", "testing", "pilots")),
                "Launch gate missing")
    for stage, expected in stages:
        covered = set()
        for job in meta["jobs"]:
            if job["stage"] != stage:
                continue
            require(job["id"] in meta["slurm_job_ids"], "Unknown job")
            for i in job["indices"]:
                name = job["id"] + ("" if (key in (EXIT,SCALING,FEATURES) and stage in ("lock","timing")) or stage in ("verify","report","pilot","screen","cpu","gpu") else f"_{i}")
                if key == SD14:
                    name = job["id"] + (f"_{i}" if stage in ("heads","lists","train") else "")
                if key in (SD12, SD13):
                    name = job["id"] + (f"_{i}" if stage == "train" else "")
                if key == SD11:
                    name = job["id"] + (f"_{i}" if stage in ("grid","train","tree") else "")
                if key == SD1:
                    name = sd1_job_id(job["id"], stage, i)
                if key == LOCAL13 and stage in ("ptree","peval","capture","lock"):
                    name = job["id"]
                if key == EXIT and job.get("pack"):
                    require(stage=="confirm" and job["indices"]==list(range(30)) and
                            job["command"][-4:]==["scripts/slurm/exit6-pack.sbatch",str(raw),stage,meta["snapshot"]],
                            "Invalid confirmation mapping")
                    name = job["id"]+f"_{i%8}"
                    require(read(raw/f"confirm-{i}.device.json")["gpu"],"Missing confirmation hardware")
                if key in (EXIT,SCALING,FEATURES) and stage=="screen":
                    name = job["id"]+f"_{i}"
                partition = "mit_normal_gpu" if stage == "train" else "mit_normal"
                if ensembles:
                    partition = job["partition"]
                    if key == SD14 and stage in ("pilot","capture","heads","validate","train"):
                        require(partition in ("mit_normal_gpu","mit_preemptable"), "SD1.4 GPU partition")
                    elif key == SD13 and stage in ("pilot","heads","validate","train"):
                        require(partition in ("mit_normal_gpu","mit_preemptable"), "SD1.3 GPU partition")
                    elif (key == SD12 and stage not in ("lock","report")) or (key == SD11 and stage in ("pilot","capture","heads","validate","train")) or (key == SD1 and stage in ("pilot","capture","screen","validate","train")) or (key == LOCAL13 and stage in ("pilot","peval","capture","train","lock","assess")) or (key == FEATURES and stage in ("pilot","screen","lock","confirm")) or (key == SCALING and stage in ("pilot","capture","screen","confirm")) or (key == EXIT and stage in ("pilot","screen","confirm","timing")) or (key == VALIDATION and stage != "report") or (key in (BUDGETED,PAIRED,FULL) and stage in ("pilot","train","gpu")):
                        require(partition == "mit_normal_gpu", "GPU partition")
                    else:
                        require(partition in ("mit_normal", "mit_preemptable"), "Wrong CPU partition")
                if records.get(name, [])[1:4] == [partition, "COMPLETED", "0:0"]:
                    covered.add(i)
        require(covered == set(expected), "Missing successful " + stage)
    archive = git(ROOT, "archive", code, "src", "configs", "scripts", ".agents/skills/research-figures")
    require(sha(archive) == meta["snapshot"] == sha((raw / "code.tar").read_bytes()), "Changed code")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        subprocess.run(["tar", "xf", "-", "-C", tmp], input=archive, check=True)
        replay = """
from pathlib import Path
import sys
from src.framework.direction1.minimal_cart.worker import collect
from src.framework.direction1.minimal_cart.report import report
collect(Path(sys.argv[1]), Path.cwd())
report(Path.cwd(), Path.cwd() / 'replay')
"""
        if ensembles:
            replay = """
from pathlib import Path
import sys
from src.framework.direction1.minimal_ensembles.collect import verify, collect
from src.framework.direction1.minimal_ensembles.report import report
verify(Path(sys.argv[1]))
collect(Path(sys.argv[1]), Path.cwd())
report(Path.cwd(), Path.cwd() / 'replay')
"""
        if key in (MAJORITY, VALIDATION, BUDGETED, PAIRED, FULL, EXIT, SCALING, FEATURES, LOCAL13, SD1, SD11, SD12, SD13, SD14):
            if "plot_commit" in meta:
                revision = meta["plot_commit"]
                require(re.fullmatch("[a-f0-9]{40}", revision), "Invalid plot revision")
                git(ROOT, "merge-base", "--is-ancestor", revision, "origin/main")
                path = "src/framework/" + study.code
                original = (dest / path).read_bytes()
                updated = git(ROOT, "show", revision + ":" + path)
                require(original.count(b"bottom=.25,wspace=.10)") == 1 and updated == original.replace(
                    b"bottom=.25,wspace=.10)", b"bottom=.25,wspace=.26 if kind == 'cost' else .10)"),
                    "Unexpected change outside panel spacing")
                (dest / path).write_bytes(updated)
            replay = """
from pathlib import Path
import sys
from src.framework.direction1.majority_controls.worker import collect
from src.framework.direction1.majority_controls.report import report
collect(Path(sys.argv[1]), Path.cwd())
report(Path.cwd(), Path.cwd() / 'replay')
"""
        if key == FULL:
            replay = """
import sys
from pathlib import Path
from src.framework.direction1.fullcost.worker import collect
collect(Path(sys.argv[1]), Path.cwd(), Path.cwd() / "replay")
"""
        if key in (EXIT, SCALING, FEATURES, LOCAL13, SD1, SD11, SD12, SD13, SD14):
            replay = """
import sys
from pathlib import Path
from src.framework.direction1.exit6.audit import collect
collect(Path(sys.argv[1]), Path.cwd(), Path.cwd() / "replay")
"""
        if key in (SD1, SD11, SD12, SD13, SD14):
            replay = ("import sys, os\nsys.path.append(os.path.join(os.environ['MLP_POOL_ROOT'],"
                      "'tools','exit6-deps'))\n" + replay.replace("exit6.audit","sd14.aggregate" if key == SD14 else "sd13.aggregate" if key == SD13 else "sd12.aggregate" if key == SD12 else "sd11.aggregate" if key == SD11 else "sd1.aggregate"))
        if key == LOCAL13:
            replay = replay.replace("exit6.audit","local13.aggregate")
        if key == FEATURES:
            replay = replay.replace("exit6.audit","features.aggregate")
        if key == SCALING:
            replay = replay.replace("exit6.audit", "scaling.aggregate")
        if key == PAIRED:
            replay = replay.replace("majority_controls","paired")
        if key == BUDGETED:
            replay = 'import os; os.environ["MKL_CBWR"]="AVX2"\n' + replay.replace("majority_controls", "budgeted")
            extra = meta["matched_gate"]
            revision = extra["sha"]
            git(ROOT,"merge-base","--is-ancestor",revision,"origin/main")
            supplement = git(ROOT,"archive",revision,"src","configs","scripts",".agents/skills/research-figures")
            cfg = git(ROOT,"show",revision+":configs/framework/budgeted-matched.yaml")
            require(sha(supplement) == sha((raw/"matched-code.tar").read_bytes())
                    and cfg == (bundle/"matched-config.yaml").read_bytes()
                    and read(raw/"matched-plan.json") == dict(sha=revision,gate=extra,config=sha(cfg),
                                                             snapshot=sha(supplement))
                    and all(extra[k]=="PASS" for k in ("science","testing","pilot")), "Supplement provenance")
            for path in ("configs/framework/budgeted-matched.yaml",
                         "src/framework/direction1/budgeted/matched.py",
                         "src/framework/direction1/budgeted/matched_report.py"):
                (dest/path).write_bytes(git(ROOT,"show",revision+":"+path))
            replay += """
from src.framework.direction1.budgeted.matched import finalize
finalize(Path(sys.argv[1]),Path.cwd(),Path.cwd()/'replay')
"""
        if key == VALIDATION:
            replay = replay.replace("majority_controls", "majority_validation")
        (dest / "replay").mkdir()
        subprocess.run([sys.executable, "-c", replay, raw], cwd=tmp, check=True,
                       env=dict(os.environ, PYTHONPATH=tmp, MPLCONFIGDIR=tmp, XDG_CACHE_HOME=tmp))
        evidence = ("infeasible.json", "metrics.csv") if ensembles else (
            "feature_manifest.json", "validation_locks.json", "metrics.csv")
        if key == MAJORITY:
            evidence = ("controls.json", "metrics.csv")
        if key == VALIDATION:
            evidence = ("controls.json", "decisions.json", "metrics.csv")
        if key == BUDGETED:
            evidence = ("records.json", "exports.json", "matched.json", "matched-exports.json")
        if key == PAIRED:
            evidence = ("records.json","ledger.json")
        if key == FULL:
            evidence = ("ledger.json","supplemental.json")
        if key in (EXIT, SCALING, FEATURES, LOCAL13, SD1, SD11, SD12, SD13, SD14):
            evidence = ("ledger.json",)
        for name in evidence:
            require((dest / name).read_bytes() == (raw / name).read_bytes(), "Changed " + name)
        for name in ("SUMMARY.md", "metrics.csv"):
            require((dest / "replay" / name).read_bytes() == (bundle / name).read_bytes(), "Changed " + name)
        images = check_images(bundle, dest / "replay", study)
    return meta, meta.get("completed_at_utc") or meta["rendered_at_utc"], images


def verify_minimal(bundle,finalize):
    study=STUDIES[MINIMAL]
    meta=read(bundle/'metadata.json')
    raw=Path(meta['raw'])
    created(bundle.name)
    rel=Path('direction1')/study.protocol/bundle.name
    require(bundle==(Path(os.environ['MLP_POOL_ROOT'])/'results'/rel).resolve() and raw==Path(os.environ['MLP_RUNS'])/rel,'Wrong location')
    registration=read(raw/'manifest.json')
    require(all(meta[k]==registration[k] for k in ('git_commit','source_branch','snapshot','protocol','seeds','config_sha256','run_id','raw','bundle'))
            and registration['run_id']==bundle.name and registration['source_branch']=='main' and registration['protocol']==study.protocol,'Wrong registration')
    require(meta['status']=='completed' or (finalize and meta['status']=='incomplete'),'Incomplete')
    code=meta['git_commit']
    git(ROOT,'merge-base','--is-ancestor',code,'origin/main')
    frozen=git(ROOT,'show',code+':configs/framework/'+study.protocol+'.yaml')
    require(frozen==(raw/'config.yaml').read_bytes()==(bundle/'config.yaml').read_bytes() and sha(frozen)==meta['config_sha256'],'Wrong plan')
    plan=yaml.safe_load(frozen)
    require(tuple(plan['tasks'])==MIN_TASKS and meta['seeds']==plan['seeds'] and len(set(plan['seeds']['paired']))==5,'Missing scope')
    if 'source_run' in registration:
        source=registration['source_run']
        created(source)
        old=read(bundle.parent/source/'metadata.json')
        require(old['status']=='completed' and old['git_commit']==registration['training_commit']
                and registration['source_sha256']==sha((bundle.parent/source/'teacher_manifest.json').read_bytes())
                and old['jobs']==meta['jobs'] and (bundle/'logs/recount.log').is_file(),'Recount lineage')
    records={r.split('|')[0]:r.split('|') for r in meta['slurm_records']}
    stages={j['stage']:j for j in meta['jobs']}
    for stage,count in [('pilot',1),('train',8),('audit',8),('report',1)]:
        j=stages[stage]
        require(j['count']==count and j['id'] in meta['slurm_job_ids'],'Wrong size')
        for i in range(count):
            task=j['id']+(f'_{i}' if count>1 else '')
            require(records[task][1:4]==['mit_normal' if stage=='report' else 'mit_normal_gpu','COMPLETED','0:0'],'Upstream failure')
    end=datetime.fromisoformat(records[stages['report']['id']][7]).astimezone(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        code_tar=git(ROOT,'archive',code,'src','configs','scripts','.agents/skills/research-figures/assets/research.mplstyle')
        require(sha(code_tar)==meta['snapshot']==sha((raw/'code.tar').read_bytes()),'Changed snapshot')
        subprocess.run(['tar','xf','-','-C',tmp],input=code_tar,check=True)
        subprocess.run([sys.executable,'-c',
            'from src.framework.direction1.minimal_teachers.report import report,Path; import sys;report(Path(sys.argv[1]),Path.cwd())',raw],
            cwd=tmp,env=dict(os.environ,PYTHONPATH=tmp,MPLCONFIGDIR=tmp,XDG_CACHE_HOME=tmp),check=True)
        for name in ('metrics.csv','curves.csv','decoders.csv','SUMMARY.md','teacher_manifest.json','decisions.json'):
            require((dest/name).read_bytes()==(bundle/name).read_bytes(),'Replay discrepancy '+name)
        images=check_images(bundle,dest,study)
    return meta,meta.get('completed_at_utc') or meta.get('rendered_at_utc') or end,images


def verify_sdv1(bundle, finalize):
    """Require full Slurm accounting and replay all scores, intervals and pixels."""
    meta = read(bundle / "metadata.json")
    raw = Path(meta["raw"])
    code = meta["git_commit"]
    require(meta["status"] == "completed" or (finalize and meta["status"] == "incomplete"), "Status")
    require(meta["protocol"] == STUDIES[SDV1].protocol and bundle.name == meta["run_id"]
            and meta["source_branch"] == "main" and Path(meta["bundle"]) == bundle, "SDV1 identity")
    require(meta["seeds"] == [73101,73103,73109,73121,73127], "SDV1 seeds")
    cfg = git(ROOT,"show",code+":configs/framework/sdv1-transformer-raw.yaml")
    require(cfg == (bundle/"config.yaml").read_bytes() == (raw/"config.yaml").read_bytes()
            and sha(cfg) == meta["config_sha256"], "Configuration")
    require(git(ROOT,"show",code+":configs/framework/sdv1-transformer-raw-r1.yaml") == (raw/"round1.yaml").read_bytes(), "Round 1")
    audit = read(raw/"audit.json")
    require(audit["sha"] == code and audit["verdict"] == "PASS", "Audit")
    passed = {r["JobID"] for r in meta["slurm_records"] if r["State"]=="COMPLETED" and r["ExitCode"]=="0:0"}
    stages = [j["stage"] for j in meta["jobs"] if j["id"] in passed]
    require(stages == ["prepare","smoke","development","fit","balance","held","measure"],"SDV1 coverage")
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)
        archive = git(ROOT,"archive",code,"src","configs","scripts",".agents/skills/research-figures")
        require(sha(archive) == meta["snapshot"], "Snapshot")
        subprocess.run(["tar","xf","-"],cwd=dest,input=archive,check=True)
        replay = dest/"replay"
        env = dict(os.environ, PYTHONPATH=str(dest)+":"+str(dest/"src")+":"+str(Path(os.environ["MLP_POOL_ROOT"])/"tools/exit6-deps"))
        subprocess.run([sys.executable,"-c","from pathlib import Path; import sys; "
                        "from src.framework.direction1.sdv1.campaign import replay; "
                        "replay(Path(sys.argv[1]),Path('replay'))",str(raw)],cwd=dest,env=env,check=True)
        for name in ("metrics.csv","rounds.json","curves.csv","screen.csv","contrasts.csv","development.csv","SUMMARY.md"):
            require((replay/name).read_bytes() == (bundle/name).read_bytes(), "Changed "+name)
        images = check_images(bundle,replay,STUDIES[SDV1])
    return meta, meta.get("completed_at_utc") or meta["rendered_at_utc"], images


def verify_vr1(bundle, finalize):
    """Require full Slurm accounting and replay all scores, intervals and pixels."""
    meta = read(bundle / "metadata.json")
    raw = Path(meta["raw"])
    code = meta["git_commit"]
    require(meta["status"] == "completed" or (finalize and meta["status"] == "incomplete"), "Status")
    require(meta["protocol"] == STUDIES[VR1].protocol and bundle.name == meta["run_id"]
            and meta["source_branch"] == "main" and Path(meta["bundle"]) == bundle, "VR1 identity")
    require(meta["seeds"] == [716221,716227,716231,716237,716241], "VR1 seeds")
    cfg = git(ROOT,"show",code+":configs/framework/vr1-verification-reuse.yaml")
    require(cfg == (bundle/"config.yaml").read_bytes() == (raw/"config.yaml").read_bytes()
            and sha(cfg) == meta["config_sha256"], "Configuration")
    require(sha((raw/"splits.json").read_bytes()) == yaml.safe_load(cfg)["split_lock"], "Row lock")
    audit = read(raw/"audit-pass.json")
    require(audit["sha"] == code and audit["verdict"] == "PASS", "Audit")
    passed = {r["JobID"] for r in meta["slurm_records"] if r["State"]=="COMPLETED" and r["ExitCode"]=="0:0"}
    seen = set()
    for j in meta["jobs"]:
        for i in j["indices"]:
            jid = j["id"] + ("_"+str(i) if j["stage"]=="seed" and not j.get("step") else "")
            if jid in passed:
                require((j["stage"],i) not in seen, "Duplicate completed job")
                seen.add((j["stage"],i))
    require(seen == {("smoke",0),("report",0),("first",0)} | {("seed",i) for i in range(5)}, "Slurm coverage")
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)
        archive = git(ROOT,"archive",code,"src","configs","scripts",".agents/skills/research-figures")
        require(sha(archive) == meta["snapshot"], "Snapshot")
        subprocess.run(["tar","xf","-"],cwd=dest,input=archive,check=True)
        replay = dest/"replay"
        env = dict(os.environ, PYTHONPATH=str(dest)+":"+str(dest/"src")+":"+str(Path(os.environ["MLP_POOL_ROOT"])/"tools/exit6-deps"))
        subprocess.run([sys.executable,"-c","from pathlib import Path; import sys; "
                        "from src.framework.direction1.vr1.campaign import collect; "
                        "collect(Path(sys.argv[1]),Path('replay'),'report')",str(raw)],cwd=dest,env=env,check=True)
        for name in ("metrics.csv","support.csv","contrasts.csv","SUMMARY.md"):
            require((replay/name).read_bytes() == (bundle/name).read_bytes(), "Changed "+name)
        images = check_images(bundle,replay,STUDIES[VR1])
    return meta, meta.get("completed_at_utc") or meta["rendered_at_utc"], images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--finalize", action="store_true", help="Complete a fully verified new ORCD report")
    args = parser.parse_args()
    bundle = args.bundle.resolve(strict=True)
    key = args.study
    print(f"Verifying {key} from {bundle.name}", flush=True)
    git(ROOT, "fetch", "--quiet", "--no-tags", "origin", STUDIES[key].branch)
    presentation = None
    if key == SDV1:
        meta, completed, images = verify_sdv1(bundle,args.finalize)
    elif key == VR1:
        meta, completed, images = verify_vr1(bundle,args.finalize)
    elif key in (MIN_CART, ENSEMBLES, MAJORITY, VALIDATION, BUDGETED, PAIRED, FULL, EXIT, SCALING, FEATURES, LOCAL13, SD1, SD11, SD12, SD13, SD14):
        meta, completed, images = verify_minimal_cart(bundle, args.finalize, key)
        if key == MAJORITY and "plot_commit" in meta:
            presentation = bundle.name, meta["plot_commit"], None
    elif key == MINIMAL:
        meta, completed, images = verify_minimal(bundle, args.finalize)
    elif key in (MLP, TREES):
        # Existing collectors provide the training bundle. Retain the original
        # replay contract and register a separate presentation on first use.
        if "source_run" not in read(bundle / "metadata.json"):
            training, end, _ = verify(key, bundle, args.finalize, legacy=True)
            if args.finalize:
                finish(bundle, training, end)
            branch = STUDIES[key].branch
            script = "scripts/replot_tree_readouts.py" if key == TREES else "scripts/replot_feature_mlp.py"
            current = file_at(ROOT, "origin/main", f"figures/{key}/README.md") or b""
            marker = next((line for line in current.decode().splitlines() if line.startswith(MARK)), None)
            prior = json.loads(marker[len(MARK):-4]) if marker else {}
            if prior.get("source_run") == bundle.name and not git(
                ROOT, "diff", "--name-only", prior["sha"], "origin/" + branch, "--",
                "src/framework/" + STUDIES[key].code, script,
                ".agents/skills/research-figures/assets/research.mplstyle"):
                bundle = bundle.parent / prior["run"]
            else:
                checkout = ROOT
                if key == TREES:
                    worktrees = git_text(ROOT, "worktree", "list", "--porcelain").split("\n\n")
                    checkout, = [Path(w.splitlines()[0][9:]) for w in worktrees
                                 if "branch refs/heads/" + branch in w.splitlines()]
                result = subprocess.check_output(
                    [sys.executable, checkout / script, bundle], cwd=checkout, text=True)
                bundle = Path(result.strip()).resolve(strict=True)
            print(f"Registered presentation {bundle}", flush=True)
            args.finalize = True
        meta, completed, images, body = verify_presentation(bundle, read(bundle/"metadata.json"), args.finalize, key)
        presentation = meta["source_run"], meta["training_commit"], body
    else:
        meta, completed, images = verify(key, bundle, args.finalize)
    if args.finalize:
        finish(bundle, meta, completed)
    push(ROOT, key, bundle.name, meta["git_commit"], completed, images, presentation)


if __name__ == "__main__":
    main()
