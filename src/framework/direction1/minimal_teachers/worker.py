import sys, time, resource, os, fcntl
from pathlib import Path
import torch, yaml
from .learn import Study
from .data import require, read_json, save_json, digest, PLAN, prepare
from .search import search
from .audit import audit


def main(raw, mode, index):
    cfg = yaml.safe_load(PLAN.read_text())
    require(
        digest(PLAN) == digest(raw / "config.yaml") == read_json(raw / "manifest.json")["config_sha256"],
        "config",
    )
    if mode == "prepare":
        prepare(raw, cfg)
        save_json(raw / "seal.json", dict(data=digest(raw / "data.json")))
        return
    require(digest(raw / "data.json") == read_json(raw / "seal.json")["data"], "data")
    task = list(cfg["tasks"])[index]
    start = time.monotonic()
    with (raw / f"{task}.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        st = Study(raw, cfg, task)
        if mode == "pilot":
            st.fit(256, cfg["seeds"]["screen"][0], st.rates[0])
        elif mode == "train":
            search(st)
        elif mode == "audit":
            audit(st, read_json(st.root / "lock.json"))
        else:
            raise ValueError(mode)
        save_json(
            raw / f"{mode}-{index}.json",
            dict(
                result_hash=(
                    digest(st.root / ("lock.json" if mode == "train" else "audit.json"))
                    if mode != "pilot"
                    else None
                ),
                seconds=time.monotonic() - start,
                gpu=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_reserved(),
                job=os.environ["SLURM_JOB_ID"],
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                bytes=sum(p.stat().st_size for p in st.root.glob("*")),
            ),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
