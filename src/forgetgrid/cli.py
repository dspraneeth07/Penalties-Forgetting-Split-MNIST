"""Command line.

    python -m forgetgrid.cli audit                                 data audit -> results/data_audit.json
    python -m forgetgrid.cli run --config config.yaml --out results/cpu-session-1
    python -m forgetgrid.cli analyse --config config.yaml --out results/cpu-session-1
    python -m forgetgrid.cli figures --out results/cpu-session-1
    python -m forgetgrid.cli posthoc --out results/cpu-session-1      exploratory analyses (not preregistered)

A full-mode run refuses to start unless the preregistration hash recorded in metadata.yaml matches
PREREGISTRATION.md and config.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import yaml

from ._paths import EXPERIMENT, RESULTS


def lf(p: Path) -> str:
    return p.read_text(encoding="utf-8").replace("\r\n", "\n")


def prereg_hash(config: Path = EXPERIMENT / "config.yaml") -> str:
    block = lf(EXPERIMENT / "PREREGISTRATION.md").split("<!-- FROZEN:BEGIN -->")[1].split("<!-- FROZEN:END -->")[0]
    return hashlib.sha256((block + "\n---\n" + lf(config)).encode("utf-8")).hexdigest()


def environment() -> dict:
    import numpy, scipy, torch

    return {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "torch": torch.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_threads_per_run": None}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forgetgrid")
    ap.add_argument("command", choices=["audit", "run", "analyse", "figures", "hash", "posthoc", "dynamics"])
    ap.add_argument("--config", default=str(EXPERIMENT / "config.yaml"))
    ap.add_argument("--out", default=str(RESULTS / "cpu-session-1"))
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cfg_path, out = Path(a.config), Path(a.out)

    if a.command == "hash":
        print(prereg_hash(cfg_path))
        return 0
    if a.command == "audit":
        from .data import audit, download, load, split_mnist

        paths = download()
        m = load()
        rep = audit(m, split_mnist(m), paths)
        (RESULTS / "data_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "files"}, indent=1))
        return 0

    cfg = yaml.safe_load(lf(cfg_path))
    if a.command == "run":
        if cfg["mode"] == "full":
            meta = yaml.safe_load(lf(EXPERIMENT / "metadata.yaml"))
            if meta["preregistration"]["sha256"] != prereg_hash(cfg_path):
                sys.exit("refusing to run: the preregistration hash in metadata.yaml does not match PREREGISTRATION.md + config.yaml")
        from .grid import run_all

        out.mkdir(parents=True, exist_ok=True)
        session = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": cfg_path.name,
                   "config_sha256": hashlib.sha256(lf(cfg_path).encode()).hexdigest(),
                   "preregistration_sha256": prereg_hash(cfg_path) if cfg["mode"] == "full" else None,
                   "environment": {**environment(), "torch_threads_per_run": cfg["threads"], "workers": cfg["workers"]}}
        t0 = time.perf_counter()
        run_all(cfg, out)
        session["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        session["elapsed_s"] = time.perf_counter() - t0
        (out / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
        print(f"session finished in {session['elapsed_s']:.0f} s")
        return 0
    if a.command == "analyse":
        from .analysis import analyse

        res = analyse(out, cfg)
        (out / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        h = res["hypotheses"]
        print(json.dumps({"sanity": res["sanity"]["pipeline_valid"], "H1": h["H1"]["verdict"], "H2": h["H2"]["verdict"],
                          "H3": h["H3"]["verdict"]}, indent=1))
        return 0
    if a.command == "posthoc":
        from .posthoc import run_all as posthoc

        res = posthoc(out)
        print(json.dumps({"reproduced_exactly": res["mechanism"]["reproduced_exactly"],
                          "coverage_boot": res["coverage"]["pooled_boot"], "coverage_t": res["coverage"]["pooled_t"]}, indent=1))
        return 0
    if a.command == "dynamics":
        from .posthoc import dynamics

        res = dynamics(out)
        (out / "posthoc_dynamics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print({m: v["reruns_identical_to_session"] for m, v in res["methods"].items()})
        return 0
    if a.command == "figures":
        from .plots import make_all

        make_all(out)
        if (out / "posthoc.json").is_file():
            from .plots import make_posthoc

            make_posthoc(out)
        return 0


if __name__ == "__main__":
    sys.exit(main())
