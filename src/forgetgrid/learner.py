"""Continual learning on Split-MNIST: three scenarios, five methods, one training loop.

Scenarios (van de Ven and Tolias, 2019):
  task    task identity given at test time: a separate two-way head per task (10 outputs, two read per task)
  domain  no task identity, the output space is the same for every task: one two-way head (even/odd digit of the pair)
  class   no task identity, the model must also infer the task: one ten-way head; during training and
          evaluation only the classes seen so far are active ("active units")

Methods: naive fine-tuning, joint training (upper bound), EWC, SI and class-balanced experience replay.
Penalty gradients are added analytically to the gradient of the task loss, so SI's path integral uses the
unregularised task-loss gradient, as in Zenke et al. (2017).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import Mnist, Task

SCENARIOS = ("task", "domain", "class")
METHODS = ("naive", "joint", "ewc", "si", "replay")


@dataclass
class RunConfig:
    scenario: str
    method: str
    seed: int
    lr: float = 1e-3
    epochs: int = 5
    batch: int = 128
    hidden: int = 400
    ewc_lambda: float = 0.0
    si_c: float = 0.0
    si_xi: float = 0.1
    fisher_samples: int = 1000
    buffer_per_class: int = 0
    order: tuple = (0, 1, 2, 3, 4)
    threads: int = 4
    evaluate: str = "test"          # "test" or "val"
    n_tasks: int | None = None      # use only the first n tasks of `order` (tuning protocol B)

    def label(self) -> str:
        extra = {"ewc": f"lambda={self.ewc_lambda:g}", "si": f"c={self.si_c:g}",
                 "replay": f"m={self.buffer_per_class}"}.get(self.method, "")
        return f"{self.method}{'(' + extra + ')' if extra else ''}"


class MLP(nn.Module):
    def __init__(self, n_out: int, hidden: int = 400):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


def n_outputs(scenario: str) -> int:
    return 2 if scenario == "domain" else 10


def head(logits: torch.Tensor, y: torch.Tensor, scenario: str, seen: torch.Tensor):
    """Scenario-specific logits and targets. `y` holds digits, `seen` is a boolean mask of classes seen so far."""
    if scenario == "task":
        first = (y // 2) * 2  # the pair (2k, 2k+1) is the task, so its two columns are 2k and 2k+1
        cols = torch.stack([first, first + 1], dim=1)
        return logits.gather(1, cols), y - first
    if scenario == "domain":
        return logits, y % 2
    if scenario == "class":
        return logits.masked_fill(~seen.unsqueeze(0), -1e9), y
    raise ValueError(scenario)


def predict_correct(model, x, y, scenario, seen, batch=4096) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            lg, tg = head(model(x[i:i + batch]), y[i:i + batch], scenario, seen)
            out.append((lg.argmax(1) == tg).numpy())
    return np.concatenate(out)


class Buffer:
    """Class-balanced memory: `m` randomly chosen training examples of each class of every finished task."""

    def __init__(self, m: int, rng: np.random.Generator):
        self.m, self.rng, self.rows = m, rng, []

    def add(self, task_rows: np.ndarray, labels: np.ndarray):
        for d in np.unique(labels[task_rows]):
            rows = task_rows[labels[task_rows] == d]
            self.rows.extend(self.rng.choice(rows, size=min(self.m, len(rows)), replace=False).tolist())

    def sample(self, k: int) -> np.ndarray:
        rows = np.asarray(self.rows)
        return rows[self.rng.integers(0, len(rows), size=k)]

    def nbytes(self) -> int:
        return len(self.rows) * 784  # uint8 pixels


def expected_fisher(model, x, y, scenario, seen, n, gen) -> list[torch.Tensor]:
    """Diagonal expected Fisher: labels sampled from the model's own predictive distribution, per-sample gradients."""
    from torch.func import functional_call, grad, vmap

    idx = torch.randperm(len(x), generator=gen)[:n]
    xs, ys = x[idx], y[idx]
    with torch.no_grad():
        lg, _ = head(model(xs), ys, scenario, seen)
        sampled = torch.multinomial(F.softmax(lg, 1), 1, generator=gen).squeeze(1)
    params = {k: v.detach() for k, v in model.named_parameters()}

    def nll(p, xi, yi, si):
        lgi, _ = head(functional_call(model, p, (xi.unsqueeze(0),)), yi.unsqueeze(0), scenario, seen)
        return F.cross_entropy(lgi, si.unsqueeze(0))

    g = vmap(grad(nll), in_dims=(None, 0, 0, 0))(params, xs, ys, sampled)
    return [(g[k] ** 2).mean(0) for k, _ in model.named_parameters()]


def run(cfg: RunConfig, data: Mnist, tasks: list[Task], return_model: bool = False, on_step=None) -> dict:
    """Train on the task stream and return the accuracy matrix R[i, j] (after task i, on task j), in stream order.

    With return_model=True the trained model and the final active-class mask are added under "model" and "seen"
    (not JSON-serialisable; used only by the post hoc analyses). `on_step(model, pos, step, seen, stream)`, if given,
    is called after every optimiser step; it must not draw random numbers. Training is identical either way."""
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg.seed)
    order = list(cfg.order)[: cfg.n_tasks or len(cfg.order)]
    stream = [tasks[k] for k in order]
    T = len(stream)

    xtr = torch.from_numpy(data.x_train).float().div_(255)
    ytr = torch.from_numpy(data.y_train)
    if cfg.evaluate == "test":
        xev, yev = torch.from_numpy(data.x_test).float().div_(255), torch.from_numpy(data.y_test)
        ev_rows = [t.test for t in stream]
    else:
        xev, yev = xtr, ytr
        ev_rows = [t.val for t in stream]

    model = MLP(n_outputs(cfg.scenario), cfg.hidden)
    params = list(model.parameters())
    batch_rng = np.random.default_rng(cfg.seed)              # identical minibatch order for every method
    replay_rng = np.random.default_rng(10_000 + cfg.seed)
    fisher_gen = torch.Generator().manual_seed(20_000 + cfg.seed)
    buffer = Buffer(cfg.buffer_per_class, replay_rng) if cfg.method == "replay" else None
    ewc_terms: list[tuple[list, list]] = []                  # (Fisher, anchor) per finished task
    si_omega = [torch.zeros_like(p) for p in params]
    si_anchor = [p.detach().clone() for p in params]
    seen = torch.zeros(10, dtype=torch.bool)

    R = np.full((T, T), np.nan)
    t0 = time.perf_counter()
    phases = [(list(range(T)), None)] if cfg.method == "joint" else [([i], i) for i in range(T)]
    for task_ids, pos in phases:
        rows = np.concatenate([stream[i].train for i in task_ids])
        for i in task_ids:
            seen[list(stream[i].classes)] = True
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        w_current = 1.0 if pos is None else 1.0 / (pos + 1)
        path = [torch.zeros_like(p) for p in params]
        start = [p.detach().clone() for p in params]
        step = 0
        if on_step is not None:
            on_step(model, pos, step, seen, stream)
        for _ in range(cfg.epochs):
            perm = rows[batch_rng.permutation(len(rows))]
            for b in range(0, len(perm), cfg.batch):
                idx = torch.from_numpy(perm[b:b + cfg.batch])
                lg, tg = head(model(xtr[idx]), ytr[idx], cfg.scenario, seen)
                loss = F.cross_entropy(lg, tg)
                if buffer is not None and buffer.rows:
                    ridx = torch.from_numpy(buffer.sample(cfg.batch))
                    rlg, rtg = head(model(xtr[ridx]), ytr[ridx], cfg.scenario, seen)
                    loss = w_current * loss + (1 - w_current) * F.cross_entropy(rlg, rtg)
                opt.zero_grad(set_to_none=False)
                loss.backward()
                task_grad = [p.grad.detach().clone() for p in params] if cfg.method == "si" else None
                with torch.no_grad():
                    if cfg.method == "ewc":
                        for fisher, anchor in ewc_terms:
                            for p, f, a in zip(params, fisher, anchor):
                                p.grad.add_(cfg.ewc_lambda * f * (p - a))
                    elif cfg.method == "si" and pos and pos > 0:
                        for p, o, a in zip(params, si_omega, si_anchor):
                            p.grad.add_(2 * cfg.si_c * o * (p - a))
                    before = [p.detach().clone() for p in params] if cfg.method == "si" else None
                opt.step()
                if cfg.method == "si":
                    with torch.no_grad():
                        for w, g, p, q in zip(path, task_grad, params, before):
                            w.add_(-g * (p - q))
                step += 1
                if on_step is not None:
                    on_step(model, pos, step, seen, stream)
        # end of a task: consolidate, store memories, evaluate
        if cfg.method == "ewc":
            fisher = expected_fisher(model, xtr[torch.from_numpy(rows)], ytr[torch.from_numpy(rows)], cfg.scenario,
                                     seen, cfg.fisher_samples, fisher_gen)
            ewc_terms.append((fisher, [p.detach().clone() for p in params]))
        if cfg.method == "si":
            with torch.no_grad():
                for o, w, p, s in zip(si_omega, path, params, start):
                    o.add_(w / ((p - s) ** 2 + cfg.si_xi))
                si_anchor = [p.detach().clone() for p in params]
        if buffer is not None:
            buffer.add(rows, data.y_train)
        model.eval()
        after = T - 1 if pos is None else pos
        for j in range(T):
            rj = torch.from_numpy(ev_rows[j])
            R[after, j] = predict_correct(model, xev[rj], yev[rj], cfg.scenario, seen).mean()
        model.train()
    elapsed = time.perf_counter() - t0
    out = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
           "label": cfg.label(), "R": R.tolist(), "wall_time_s": elapsed,
           "buffer_bytes": buffer.nbytes() if buffer else 0,
           "n_params": int(sum(p.numel() for p in params))}
    out.update(summarise(R, joint=cfg.method == "joint"))
    if return_model:
        out["model"], out["seen"] = model, seen
    return out


def summarise(R: np.ndarray, joint: bool = False) -> dict:
    """Final average accuracy, average forgetting (Chaudhry et al., 2018) and backward transfer (Lopez-Paz and
    Ranzato, 2017), all in stream order. Joint training has only a final row."""
    T = R.shape[0]
    final = float(np.mean(R[T - 1]))
    if joint or T == 1:
        return {"final_avg_acc": final, "forgetting": None, "bwt": None, "acc_curve": None}
    forget = float(np.mean([np.max(R[j:T - 1, j]) - R[T - 1, j] for j in range(T - 1)]))
    bwt = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))
    curve = [float(np.mean(R[i, : i + 1])) for i in range(T)]
    return {"final_avg_acc": final, "forgetting": forget, "bwt": bwt, "acc_curve": curve}
