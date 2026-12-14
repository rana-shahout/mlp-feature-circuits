"""Idempotent stage workers. Serialize retries, retain failed cells and continue siblings."""

import os, sys, fcntl, time, traceback, subprocess
from pathlib import Path
import torch
from ..artifacts import read_json, save_json, digest
from ..cart.site_sources import require
from ..cart.batchtopk_study import plan_for
from ..dictionary.repair_report import index
from . import sources as S, students as G, online

TITLE = "## Direction 1 — Feature MLP distillation"
KEY = "direction1/feature-mlp-distillation"


def accounting(b, m):
    records = subprocess.check_output(
        [
            "sacct",
            "-X",
            "-nP",
            "-j",
            ",".join(map(str, m["slurm_job_ids"])),
            "-o",
            "JobID,Partition,State,ExitCode,Elapsed,NodeList,AllocTRES,End",
        ],
        text=True,
        env=dict(os.environ, TZ="UTC"),
    )
    m["slurm_records"] = records.splitlines()
    (b / "slurm.txt").write_text(records)
    return {r.split("|")[0]: r.split("|")[2:4] for r in m["slurm_records"]}


def collect(raw, b):
    m = read_json(b / "metadata.json")
    if m["status"] == "completed":
        return
    accounting(b, m)
    failures = [read_json(p) for p in sorted(raw.glob("failed-*.json"))]
    save_json(b / "failures.json", failures)
    m.update(
        status="incomplete",
        checkpoint_paths=[
            str(p) for p in raw.glob("cells/*/*.pt") if p.stem not in ("test", "fit", "validation")
        ],
        gpu_type=sorted({read_json(p)["gpu"] for p in raw.glob("cells/*/model.json")}),
    )
    save_json(b / "metadata.json", m)
    index(b, "incomplete", TITLE)
    require(not failures and (b / "SUMMARY.md").exists(), "incomplete experiment")
    subprocess.run(
        [
            sys.executable,
            Path.home() / "mlp-feature-circuits/scripts/publish_figures.py",
            KEY,
            b,
            "--finalize",
        ],
        check=True,
    )


def worker(raw, cfg, b, stage, j):
    dev = G.cells(cfg, True)
    ev = G.cells(cfg)
    tasks = []

    def add(fn, *args):
        tasks.append((fn, args))

    if stage == "audit":
        for d in cfg["shapes"]:
            for i in range(6 if d == S.RM else 1):
                add(S.prepare, d, i)
    elif stage in ("pilot", "pilot_cpu"):
        pilot = raw / "pilot"
        pilot.mkdir(exist_ok=True)
        for key in ("config.yaml", "banks"):
            if not (pilot / key).exists():
                (pilot / key).symlink_to(raw / key)
        pilot_cfg = cfg | dict(epochs=4, minimum=4)
        for d, s in G.panels(cfg):
            cell = (d, s, "oa", 0)
            folder = S.cellpath(pilot, cell)
            start = time.monotonic()
            if stage == "pilot":
                S.dictionary(pilot, cfg, cell, True)
            else:
                S.cache(pilot, cfg, cell)
                G.fit(pilot, pilot_cfg, cell, True)
            save_json(
                folder / (stage + ".json"),
                dict(seconds=time.monotonic() - start, cell=list(cell), job=os.environ["SLURM_JOB_ID"]),
            )
    elif stage in ("dev_dict", "eval_dict"):
        todo = [c for c in (dev if stage == "dev_dict" else ev) if S.new_fit(*c)]
        for cell in todo[j :: (12 if stage == "dev_dict" else 30)]:
            add(S.dictionary, cell)
    elif stage == "dev_cache":
        for cell in dev[j::6]:
            add(S.cache, cell)
    elif stage == "screen":
        add(G.fit, dev[j])
    elif stage == "shortlist":
        add(G.screen)
    elif stage == "eval_cache":
        for cell in ev[j::30]:
            add(S.cache, cell)
    elif stage == "fit":
        for cell in ev[j::70]:
            add(G.fit, cell)
    elif stage == "lock":
        add(G.lock)
    elif stage == "test_banks":
        for d in cfg["shapes"]:
            for i in range(1, 6) if d == S.RM else [1]:
                add(S.prepare, d, i, True)
    elif stage == "test":
        for cell in ev[j::30]:
            add(online.evaluate, cell)
    elif stage == "report":
        from .report import report

        report(raw, cfg, b)
    elif stage == "collect":
        collect(raw, b)
    else:
        raise ValueError(stage)
    errors = []
    for fn, args in tasks:
        try:
            print(fn.__name__, args, flush=True)
            fn(raw, cfg, *args)
        except Exception:
            errors.append(dict(task=fn.__name__, args=args, trace=traceback.format_exc()))
            traceback.print_exc()
    require(not errors, str(errors))


if __name__ == "__main__":
    stage = sys.argv[1]
    raw = Path(sys.argv[2])
    cfg = plan_for(raw)
    m = read_json(raw / "manifest.json")
    require(m["config_sha256"] == digest(raw / "config.yaml"), "changed plan")
    b = Path(m["bundle"])
    j = int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
    key = f"{stage}-{j}"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with (raw / (key + ".lock")).open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        failure = raw / f"failed-{key}.json"
        try:
            worker(raw, cfg, b, stage, j)
            if failure.exists():
                failure.rename(raw / f"recovered-{key}.json")
        except Exception:
            save_json(
                failure,
                dict(
                    stage=stage, index=j, job=os.environ.get("SLURM_JOB_ID"), trace=traceback.format_exc()
                ),
            )
            raise
