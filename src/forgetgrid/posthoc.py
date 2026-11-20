"""Post hoc analyses. These were NOT preregistered; they were added after the confirmatory analysis to explain
and qualify it, and are labelled as exploratory everywhere they are reported.

1. mechanism   Re-runs class-IL naive, EWC, SI and replay (m=10) with seeds 0-4 and the session's hyperparameters,
               checks that each rerun reproduces the session's accuracy matrix exactly, and measures where the
               final model's test predictions go (confusion matrix, share assigned to the last task's classes) and
               how the output-layer biases and weight norms of each class end up.
2. coverage    Treats the 20-seed mean of each configuration as the target and asks how often a 95% interval
               computed from 5 seeds contains it: percentile bootstrap against Student t.
3. precision   Paired standard deviations and the minimum detectable paired difference at n=5 and n=20
               (two-sided alpha 0.05, power 0.8).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from .analysis import load_group

MECH_METHODS = ["naive", "ewc", "si", "replay10"]
SCEN = ("task", "domain", "class")


def _cfg_from_run(run: dict) -> dict:
    c = dict(run["config"])
    c["order"] = tuple(c["order"])
    return c


def mechanism(session: Path) -> dict:
    import torch

    from .data import load, split_mnist
    from .learner import RunConfig, head, run

    m = load()
    tasks = split_mnist(m)
    main = load_group(session, "main")
    xte = torch.from_numpy(m.x_test).float().div_(255)
    yte = m.y_test
    out = {"methods": {}, "reproduced_exactly": True}
    for meth in MECH_METHODS:
        conf_all, last_share, bias_all, wnorm_all, reproduced = [], [], [], [], []
        for seed in sorted(main["class"][meth]):
            original = main["class"][meth][seed]
            r = run(RunConfig(**_cfg_from_run(original)), m, tasks, return_model=True)
            reproduced.append(r["R"] == original["R"])
            model, seen = r["model"], r["seen"]
            model.eval()
            with torch.no_grad():
                logits, _ = head(model(xte), torch.from_numpy(yte), "class", seen)
            pred = logits.argmax(1).numpy()
            conf = np.zeros((10, 10))
            np.add.at(conf, (yte, pred), 1)
            conf_all.append(conf / conf.sum(1, keepdims=True))
            last = list(tasks[r["config"]["order"][-1]].classes)
            last_share.append(float(np.isin(pred, last).mean()))
            layer = model.net[-1]
            bias_all.append(layer.bias.detach().numpy().copy())
            wnorm_all.append(layer.weight.detach().norm(dim=1).numpy().copy())
        out["reproduced_exactly"] &= all(reproduced)
        out["methods"][meth] = {
            "reruns_identical_to_session": int(sum(reproduced)), "n": len(reproduced),
            "confusion_mean": np.mean(conf_all, 0).tolist(),
            "share_predicted_as_last_task": {"mean": float(np.mean(last_share)), "values": last_share},
            "output_bias_mean": np.mean(bias_all, 0).tolist(),
            "output_weight_norm_mean": np.mean(wnorm_all, 0).tolist(),
            "last_minus_old_bias": float(np.mean([b[8:].mean() - b[:8].mean() for b in bias_all])),
            "last_over_old_weight_norm": float(np.mean([w[8:].mean() / w[:8].mean() for w in wnorm_all])),
        }
    return out


def coverage(session: Path, n_sub: int = 5, draws: int = 3000, n_boot: int = 2000, seed: int = 0) -> dict:
    """Empirical coverage of 5-seed 95% intervals for the 20-seed mean, per configuration and pooled."""
    main, rob = load_group(session, "main"), load_group(session, "robust")
    rng = np.random.default_rng(seed)
    tcrit = stats.t.ppf(0.975, n_sub - 1)
    res, boot_hits, t_hits = {}, [], []
    for sc in SCEN:
        for meth in main[sc]:
            vals = np.array([r["final_avg_acc"] for r in {**main[sc][meth], **rob[sc][meth]}.values()])
            if len(vals) < 20 or vals.std() == 0:
                continue
            target = vals.mean()
            subs = np.array([rng.choice(vals, n_sub, replace=False) for _ in range(draws)])
            means = subs.mean(1)
            half = tcrit * subs.std(1, ddof=1) / np.sqrt(n_sub)
            t_cover = (means - half <= target) & (target <= means + half)
            idx = rng.integers(0, n_sub, size=(draws, n_boot, n_sub))
            bm = np.take_along_axis(subs[:, None, :].repeat(n_boot, 1), idx, 2).mean(2)
            lo, hi = np.percentile(bm, [2.5, 97.5], axis=1)
            b_cover = (lo <= target) & (target <= hi)
            res[f"{sc}/{meth}"] = {"boot": float(b_cover.mean()), "t": float(t_cover.mean()),
                                   "boot_width": float((hi - lo).mean()), "t_width": float((2 * half).mean())}
            boot_hits.append(b_cover.mean())
            t_hits.append(t_cover.mean())
    return {"n_sub": n_sub, "draws": draws, "n_boot": n_boot, "per_config": res,
            "pooled_boot": float(np.mean(boot_hits)), "pooled_t": float(np.mean(t_hits)),
            "min_boot": float(np.min(boot_hits)), "min_t": float(np.min(t_hits)), "n_configs": len(res),
            "width_ratio_boot_over_t": float(np.mean([v["boot_width"] / v["t_width"] for v in res.values()]))}


def precision(session: Path) -> dict:
    """Paired SD of replay(10) - EWC per scenario, and the minimum detectable difference (alpha .05, power .8)."""
    main, rob = load_group(session, "main"), load_group(session, "robust")
    out = {}
    for sc in SCEN:
        both = {m: {**main[sc][m], **rob[sc][m]} for m in ("replay10", "ewc")}
        d = np.array([both["replay10"][s]["final_avg_acc"] - both["ewc"][s]["final_avg_acc"] for s in sorted(both["ewc"])])
        sd = d.std(ddof=1)
        mde = {n: float((stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.8, n - 1)) * sd / np.sqrt(n)) for n in (5, 20)}
        out[sc] = {"paired_sd": float(sd), "mde_n5": mde[5], "mde_n20": mde[20], "mean_diff_20": float(d.mean()),
                   "cohen_dz_20": float(d.mean() / sd) if sd > 0 else None}
    per_seed = {}
    for sc in SCEN:
        per_seed[sc] = {m: [main[sc][m][s]["final_avg_acc"] for s in sorted(main[sc][m])] for m in main[sc]}
    sds = {sc: {m: float(np.std([r["final_avg_acc"] for r in {**main[sc][m], **rob[sc][m]}.values()], ddof=1))
                for m in main[sc]} for sc in SCEN}
    return {"replay10_vs_ewc": out, "per_seed_final_acc": per_seed, "seed_sd_20": sds}


def plasticity(session: Path) -> dict:
    main = load_group(session, "main")
    return {sc: {m: {"plasticity": float(np.mean([np.mean(np.diag(np.array(r["R"]))) for r in runs.values()])),
                     "R_mean": np.mean([np.array(r["R"]) for r in runs.values()], 0).tolist()}
                 for m, runs in main[sc].items()} for sc in SCEN}


def run_all(session: Path) -> dict:
    res = {"label": "POST HOC, NOT PREREGISTERED", "coverage": coverage(session), "precision": precision(session),
           "plasticity": plasticity(session), "mechanism": mechanism(session)}
    (session / "posthoc.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def dynamics(session: Path, every: int = 25, probe: int = 512) -> dict:
    """Exploratory test of Proposition 1 during training (class-IL, seeds 0-4). Every `every` steps of tasks 2-5:
    old-class probability mass on a fixed probe of the current task's validation rows, drift of the old classes'
    output biases since the task began, and accuracy on the validation rows of the earlier tasks. Validation rows
    only; the callback draws no random numbers, and each rerun is checked against the session's accuracy matrix."""
    import torch

    from .data import load, split_mnist
    from .learner import RunConfig, head, run

    m = load()
    tasks = split_mnist(m)
    main = load_group(session, "main")
    xtr = torch.from_numpy(m.x_train).float().div_(255)
    ytr = torch.from_numpy(m.y_train)
    out = {"every": every, "probe": probe, "methods": {}}
    for meth in MECH_METHODS:
        traces, same = [], []
        for seed in sorted(main["class"][meth]):
            original = main["class"][meth][seed]
            rec, state = [], {}

            def hook(model, pos, step, seen, stream):
                if pos is None or pos == 0 or step % every:
                    return
                with torch.no_grad():
                    cur = stream[pos].classes
                    old_mask = seen.clone()
                    old_mask[list(cur)] = False
                    bias = model.net[-1].bias
                    if step == 0:
                        state["b0"] = bias.detach().clone()
                    pr = torch.from_numpy(stream[pos].val[:probe])
                    lg, _ = head(model(xtr[pr]), ytr[pr], "class", seen)
                    mass = torch.softmax(lg, 1)[:, old_mask].sum(1).mean().item()
                    drift = (bias - state["b0"])[old_mask].mean().item()
                    orow = torch.from_numpy(np.concatenate([stream[j].val for j in range(pos)]))
                    olg, oy = head(model(xtr[orow]), ytr[orow], "class", seen)
                    acc = (olg.argmax(1) == oy).float().mean().item()
                rec.append((pos, step, mass, drift, acc))

            r = run(RunConfig(**_cfg_from_run(original)), m, tasks, on_step=hook)
            same.append(r["R"] == original["R"])
            traces.append(rec)
        arr = np.array(traces)  # seeds x points x 5
        out["methods"][meth] = {"pos": arr[0, :, 0].astype(int).tolist(), "step": arr[0, :, 1].astype(int).tolist(),
                                "old_mass": arr[:, :, 2].mean(0).tolist(), "bias_drift": arr[:, :, 3].mean(0).tolist(),
                                "old_acc": arr[:, :, 4].mean(0).tolist(), "reruns_identical_to_session": int(sum(same)),
                                "end_of_task_old_mass": [float(arr[:, i, 2].mean()) for i in range(arr.shape[1])
                                                         if i + 1 == arr.shape[1] or arr[0, i + 1, 0] != arr[0, i, 0]]}
    return out
