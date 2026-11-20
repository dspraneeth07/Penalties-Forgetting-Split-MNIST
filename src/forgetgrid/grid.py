"""Experiment driver: hyperparameter tuning on validation data, the main grid, ablations and robustness seeds.

Every run is written to results/<session>/runs/<group>/<name>.json as soon as it finishes, and skipped if that
file already exists, so an interrupted session resumes where it stopped.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .learner import RunConfig

_DATA = None


def _init():
    global _DATA
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from .data import load, split_mnist

    m = load()
    _DATA = (m, split_mnist(m))


def _work(item):
    path, cfg = item
    from .learner import run

    out = run(RunConfig(**cfg), *_DATA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out), encoding="utf-8")
    return path


def name(cfg: dict) -> str:
    extra = {"ewc": f"_lam{cfg.get('ewc_lambda', 0):g}", "si": f"_c{cfg.get('si_c', 0):g}",
             "replay": f"_m{cfg.get('buffer_per_class', 0)}"}.get(cfg["method"], "")
    tail = f"_lr{cfg['lr']:g}_e{cfg['epochs']}_o{''.join(map(str, cfg['order']))}_{cfg['evaluate']}"
    tail += f"_n{cfg['n_tasks']}" if cfg.get("n_tasks") else ""
    return f"{cfg['scenario']}_{cfg['method']}{extra}_s{cfg['seed']}{tail}"


def execute(jobs: list[tuple[str, dict]], root: Path, workers: int) -> list[dict]:
    """jobs: (group, config dict). Returns the loaded results in the same order."""
    items = [(str(root / "runs" / g / (name(c) + ".json")), c) for g, c in jobs]
    todo = [it for it in items if not Path(it[0]).is_file()]
    if todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
            for i, path in enumerate(pool.map(_work, todo, chunksize=1), 1):
                if i % 25 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} runs done", flush=True)
    return [json.loads(Path(p).read_text(encoding="utf-8")) for p, _ in items]


def base(cfg: dict, scenario: str, method: str, seed: int, **kw) -> dict:
    out = dict(scenario=scenario, method=method, seed=seed, epochs=cfg["epochs"], batch=cfg["batch"],
               hidden=cfg["hidden"], fisher_samples=cfg["fisher_samples"], si_xi=cfg["si_xi"],
               order=list(cfg["order"]), threads=cfg["threads"], evaluate="test", n_tasks=None, lr=1e-3)
    out.update(kw)
    return out


def tune(cfg: dict, root: Path, protocol: str) -> dict:
    """Protocol A: score = mean validation accuracy over all five tasks after the last task (uses future tasks).
    Protocol B: only the first two tasks of the stream are used, and scored after task two (no future tasks).
    Learning rate is chosen per scenario on naive fine-tuning, then held fixed for every method in that scenario.
    Ties go to the smaller penalty strength."""
    n = None if protocol == "A" else cfg["tuning_B_tasks"]
    s = cfg["tuning_seed"]
    chosen = {}
    for sc in ("task", "domain", "class"):
        lr_runs = execute([(f"tune{protocol}", base(cfg, sc, "naive", s, lr=lr, evaluate="val", n_tasks=n))
                           for lr in cfg["lr_grid"]], root, cfg["workers"])
        lr_scores = {r["config"]["lr"]: r["final_avg_acc"] for r in lr_runs}
        lr = max(cfg["lr_grid"], key=lambda v: (lr_scores[v], -cfg["lr_grid"].index(v)))
        ewc = execute([(f"tune{protocol}", base(cfg, sc, "ewc", s, lr=lr, ewc_lambda=v, evaluate="val", n_tasks=n))
                       for v in cfg["ewc_lambda_grid"]], root, cfg["workers"])
        si = execute([(f"tune{protocol}", base(cfg, sc, "si", s, lr=lr, si_c=v, evaluate="val", n_tasks=n))
                      for v in cfg["si_c_grid"]], root, cfg["workers"])
        ewc_scores = {r["config"]["ewc_lambda"]: r["final_avg_acc"] for r in ewc}
        si_scores = {r["config"]["si_c"]: r["final_avg_acc"] for r in si}
        best = lambda sc_: max(sorted(sc_), key=lambda v: (round(sc_[v], 12), -v))
        chosen[sc] = {"lr": lr, "lr_scores": lr_scores, "ewc_lambda": best(ewc_scores), "ewc_scores": ewc_scores,
                      "si_c": best(si_scores), "si_scores": si_scores}
    (root / f"tuning_{protocol}.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    return chosen


def method_grid(cfg, hp, seeds, scenarios=("task", "domain", "class"), methods=None, **kw):
    methods = methods or ["naive", "joint", "ewc", "si"] + [f"replay{m}" for m in cfg["buffer_sizes"]]
    jobs = []
    for sc in scenarios:
        h = hp[sc]
        for m in methods:
            for s in seeds:
                if m.startswith("replay"):
                    c = base(cfg, sc, "replay", s, lr=h["lr"], buffer_per_class=int(m[6:]), **kw)
                elif m == "ewc":
                    c = base(cfg, sc, "ewc", s, lr=h["lr"], ewc_lambda=h["ewc_lambda"], **kw)
                elif m == "si":
                    c = base(cfg, sc, "si", s, lr=h["lr"], si_c=h["si_c"], **kw)
                else:
                    c = base(cfg, sc, m, s, lr=h["lr"], **kw)
                jobs.append(c)
    return jobs


def run_all(cfg: dict, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    print("tuning, protocol A (full stream, validation)", flush=True)
    hpA = tune(cfg, root, "A")
    print("tuning, protocol B (first two tasks, validation)", flush=True)
    hpB = tune(cfg, root, "B")
    W = cfg["workers"]
    print("main grid", flush=True)
    execute([("main", c) for c in method_grid(cfg, hpA, cfg["seeds"])], root, W)
    print("ablation: hyperparameters from protocol B", flush=True)
    execute([("abl_tuningB", c) for c in method_grid(cfg, hpB, cfg["seeds"], methods=["ewc", "si"])], root, W)
    print("ablation: shuffled task order", flush=True)
    execute([("abl_order", c) for c in method_grid(cfg, hpA, cfg["seeds"], methods=cfg["ablation_methods"],
                                                    order=list(cfg["shuffled_order"]))], root, W)
    print("ablation: one epoch per task", flush=True)
    execute([("abl_epochs", c) for c in method_grid(cfg, hpA, cfg["seeds"], methods=cfg["ablation_methods"],
                                                     epochs=cfg["ablation_epochs"])], root, W)
    if cfg.get("robustness_seeds"):
        print("robustness: additional seeds", flush=True)
        execute([("robust", c) for c in method_grid(cfg, hpA, cfg["robustness_seeds"])], root, W)
