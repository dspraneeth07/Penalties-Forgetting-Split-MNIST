# Parameter Penalties Do Not Protect Old Classes: A Preregistered, Seed-Paired Replication of Catastrophic Forgetting on Split-MNIST

Code, data audit, preregistration and every result file for the paper

> Dhadi Sai Praneeth Reddy. *Parameter Penalties Do Not Protect Old Classes: A Preregistered, Seed-Paired Replication of Catastrophic Forgetting on Split-MNIST.* Preprint, 2026. [PDF](paper/paper.pdf)

Dhadi Sai Praneeth Reddy · Department of Computer Science and Engineering, Vasavi College of Engineering, Hyderabad, India · dspraneeth07@gmail.com · ORCID [0009-0002-1272-4666](https://orcid.org/0009-0002-1272-4666)

Keywords: continual learning, catastrophic forgetting, class-incremental learning, EWC, synaptic intelligence, experience replay, replication, preregistration

## The question

Continual-learning methods are compared as if they had one ranking. The literature says they do not: whether the model is told the task at test time decides which method wins. This experiment replicates that claim under a protocol frozen before any data were seen. Only the method, the scenario and the buffer size vary; network, optimiser, data, initial weights and minibatch order are shared, so every comparison is paired by seed.

## Study design

<p align="center"><img src="paper/figures/study-overview.png" alt="Study overview" width="92%"></p>

<p align="center"><img src="paper/figures/architecture.png" alt="Network, scenario heads and training step" width="92%"></p>

## Result: the scenario decides the comparison

<p align="center"><img src="figures/final-accuracy.png" alt="Final average accuracy by method and scenario" width="92%"></p>

| | Task-IL | Domain-IL | Class-IL |
|:--|--:|--:|--:|
| Naive fine-tuning | 95.3 | 61.2 | 19.9 |
| EWC | 98.4 | 79.4 | 19.9 |
| SI | 98.2 | 82.7 | 19.9 |
| Replay, 10 examples per class | 98.2 | 82.9 | **63.3** |
| Replay, 50 examples per class | 98.5 | 93.0 | **84.5** |
| Joint training (upper bound) | 99.5 | 98.3 | 97.7 |

Final average test accuracy (%) after five tasks, mean over five seeds. Intervals are in the paper.

- **When the model must choose among all classes (class-IL), EWC and SI do nothing measurable.** They score exactly what naive fine-tuning scores (19.9%), for every penalty strength over nine orders of magnitude. Replay with ten stored examples per class leads the best regulariser by **+43.4 points** (95% interval +41.5 to +45.2). **H1 supported.**
- **When the task is given (task-IL), the gap vanishes:** −0.2 points (−0.5 to +0.2). The advantage of replay grows by **+43.5 points** between the two scenarios. **H2 supported.**
- **Even one stored example per class** (7.7 KiB) beats the regularisers in class-IL, by +6.5 points.
- **Tuning with future tasks barely matters here.** Choosing hyperparameters on the first two tasks instead of all five moved EWC and SI by about a point or less.
- **Low forgetting can mean no learning.** In domain-IL, EWC forgets least (3.2%) but learns each new task to only 81.9%, so it ranks third on final accuracy.
- **Why, formally.** In class-IL the softmax loss on new data never rewards an old class; a quadratic penalty can only slow the decline (two propositions, with proofs).
- **How fast (exploratory).** The regularised models lose earlier tasks within the first 25 updates of each new task, and assign 100% of test images to the last task's classes, even when EWC's penalty restores the old biases.
- **Five-seed bootstrap intervals are too narrow (exploratory):** 86% coverage against 96% for t intervals.
- **All verdicts held over 20 seeds.** Both validity checks passed. H3 (the ranking changes) is supported by its rule, but partly through the order of tied methods; H2 is the robust statement.

## How it was done

| | |
|---|---|
| Data | MNIST, four official files verified against published MD5s; five tasks (0/1 … 8/9); fixed 10% validation split per task |
| Network | MLP 784–400–400–out, Adam, batch 128, 5 epochs per task |
| Methods | Naive, joint, EWC (true Fisher, penalty per task), SI (ξ = 0.1), class-balanced replay m ∈ {1, 5, 10, 50} |
| Tuning | Validation only, separate tuning seed; λ ∈ 10⁰…10⁹, c ∈ 10⁻²…10⁴; protocol A (all tasks) and B (first two tasks) |
| Statistics | 5 paired seeds; bootstrap and t intervals must agree for a verdict; Holm across scenarios; 15 robustness seeds |
| Preregistration | Hash `f0d913e5…` in `metadata.yaml`; the run refuses to start without it |
| Compute | 744 runs, 29.7 minutes, laptop CPU, no GPU |

## Repository layout

| Path | Contents |
|---|---|
| `src/forgetgrid/` | The package: data download and audit, training, evaluation, statistics, figures. `cli.py` is the entry point |
| `tests/` | Unit tests on synthetic data (no download, no GPU) |
| `PREREGISTRATION.md` | The protocol. The block between `FROZEN:BEGIN` and `FROZEN:END` was fixed before the main session |
| `config.yaml` | The configuration of the paper's session (hashed together with the frozen block) |
| `config.small.yaml` | A small smoke-test configuration that runs in minutes |
| `metadata.yaml` | The recorded preregistration hash, checked before a full run |
| `results/cpu-session-1/` | The session reported in the paper; `analysis.json` holds the confirmatory analysis |
| `results/` | Data audit (`data_audit.json`), results table, console logs |
| `figures/` | Figures produced by the package |
| `paper/` | The manuscript (`paper.pdf`), its LaTeX source and the scripts that write every number, table and figure |
| `requirements.txt` | Exact package versions used for the paper |

## Setup

Python 3.14 (the version used for the paper; the pinned packages need a recent Python). Any recent laptop CPU; no GPU is used (the run hides GPUs). The paper's session took 29.7 minutes for 744 runs on a laptop CPU.

```bash
git clone https://github.com/dspraneeth07/penalties-forgetting-split-mnist.git
cd penalties-forgetting-split-mnist
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Run the tests

```bash
python -m pytest tests
```

The tests use synthetic data and finish in seconds. One test is skipped until the dataset has been downloaded (step 3).

## 2. Check the preregistration hash

```bash
cd src
python -m forgetgrid.cli hash
```

This prints the SHA-256 of the frozen part of `PREREGISTRATION.md` together with `config.yaml`. It must equal

```
f0d913e5f866151d8b3996aab8f1c15c08b0db21f535fa55068a67ac35e48413
```

the value recorded in `metadata.yaml`. If one character of the frozen protocol or the configuration changes, the hash
changes and a full run refuses to start.

## 3. Download and audit the data

```bash
python -m forgetgrid.cli audit
```

Downloads the public dataset, checks every file against its published MD5 digest and writes `results/data_audit.json`.
The data are cached in `.cache/` inside the repository.

## 4. Quick smoke test (about 3 minutes on a laptop CPU)

```bash
python -m forgetgrid.cli run     --config ../config.small.yaml --out ../results/smoke
python -m forgetgrid.cli analyse --config ../config.small.yaml --out ../results/smoke
```

This only checks that the whole pipeline works on your machine. The smoke configuration uses far fewer runs and
much less training, so the verdicts and sanity flags it prints are not meaningful; use step 5 or 6 for the paper's results.

## 5. Full reproduction of the paper's session

```bash
python -m forgetgrid.cli run     --config ../config.yaml --out ../results/my-session
python -m forgetgrid.cli analyse --config ../config.yaml --out ../results/my-session
python -m forgetgrid.cli figures --out ../results/my-session
python -m forgetgrid.cli posthoc  --out ../results/my-session     # exploratory analyses (Section 7)
python -m forgetgrid.cli dynamics --out ../results/my-session     # collapse dynamics
```

`analyse` prints the verdict for each preregistered hypothesis; compare it with `results/cpu-session-1/analysis.json`.

## 6. Re-check the paper without re-training

Every number in the paper is computed from the saved session, so the analysis can be checked without any training:

```bash
python -m forgetgrid.cli analyse --config ../config.yaml --out ../results/cpu-session-1
cd ../paper
python generate.py && python extended.py      # numbers, tables and figures from results/cpu-session-1
```

## 7. Rebuild the PDF

```bash
cd paper/tmlr
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
bibtex paper
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
```

Uses the TMLR style files in `paper/tmlr/`. Without `\def\PREPRINT{1}` the anonymous review version is produced.

## What reproduces exactly

| Output | Reproducibility |
|---|---|
| Data files | Exact: MD5 and SHA-256 recorded in `results/data_audit.json` |
| Data splits | Exact: fixed seeds, independent of the run seed |
| Accuracies | Identical on the same hardware, library versions and thread count; small floating-point differences across machines |
| Intervals and verdicts | Exact given the saved per-run results (fixed bootstrap seed) |
| Timings | Depend on the machine |
| Tables, figures and paper numbers | Exact given `analysis.json` |

## Citation

```bibtex
@misc{penaltiesforgettingsplitmnist2026,
  author = {Dhadi Sai Praneeth Reddy},
  title  = {Parameter Penalties Do Not Protect Old Classes: A Preregistered, Seed-Paired Replication of Catastrophic Forgetting on Split-MNIST},
  year   = {2026},
  url    = {https://github.com/dspraneeth07/penalties-forgetting-split-mnist}
}
```

See also `CITATION.cff`.

## Licence

Code: Apache-2.0 (`LICENSE`). Paper, figures and documentation: CC-BY-4.0. The dataset keeps its own licence.

## Contact

Dhadi Sai Praneeth Reddy, dspraneeth07@gmail.com
