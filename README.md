<div align="center">

<img src="assets/logo.svg" width="116" alt="ForgetGrid logo">

<h1>Parameter Penalties Do Not Protect Old Classes: A Preregistered, Seed-Paired Replication of Catastrophic Forgetting on Split-MNIST</h1>

<p><em>EWC and SI against experience replay on Split-MNIST in task-, domain- and class-incremental learning: a preregistered, seed-paired replication.</em></p>

<p>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white" alt="Python: 3.14"></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch: 2.14"></a>
<a href="tests/"><img src="https://img.shields.io/badge/Tests-28%20passing-2ea44f" alt="Tests: 28 passing"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-0a7bbb" alt="License: Apache 2.0"></a>
</p>

<p><a href="#summary">Summary</a> &nbsp;|&nbsp; <a href="#method">Method</a> &nbsp;|&nbsp; <a href="#result">Result</a> &nbsp;|&nbsp; <a href="#reproduce">Reproduce</a> &nbsp;|&nbsp; <a href="#repository-layout">Layout</a> &nbsp;|&nbsp; <a href="#citation">Citation</a> &nbsp;|&nbsp; <a href="#license">License</a></p>

</div>

---

## Summary

Continual-learning methods are often compared as if they had one ranking. The literature says they do not: whether the model is told the task at test time decides which method wins. This study replicates that claim under a protocol frozen before any data were seen. Only the method, the scenario and the buffer size vary. Network, optimiser, data, initial weights and minibatch order are shared, so every comparison is paired by seed. The Python package is `forgetgrid` (project name **ForgetGrid**).

## Method

| | |
|:--|:--|
| **Data** | MNIST, four official files verified against published MD5s; five tasks (0/1 to 8/9); a fixed 10% validation split per task |
| **Network** | MLP 784-400-400-out, Adam, batch 128, 5 epochs per task |
| **Methods** | Naive fine-tuning, joint training, EWC, SI and class-balanced replay with 1, 5, 10 and 50 examples per class |
| **Tuning** | Validation only, separate tuning seed; penalty strengths over nine orders of magnitude |
| **Statistics** | 5 paired seeds; bootstrap and t intervals must agree for a verdict; Holm correction across scenarios; 15 robustness seeds |
| **Compute** | 744 runs in 29.7 minutes on a laptop CPU |
| **Software** | Python 3.14 with NumPy, SciPy, pandas, PyTorch, CPU build, scikit-learn, matplotlib, PyYAML, pytest; exact versions in `requirements.txt` |

<p align="center"><img src="assets/study-overview.png" width="86%" alt="Study design."></p>
<p align="center"><sub>Study design.</sub></p>

## Result

The confirmatory session ran on 2026-11-17 (five paired seeds, 744 runs, session valid). Every number below is from `results/cpu-session-1/analysis.json`.

| Hypothesis | What was tested | Result | Verdict |
|:--|:--|:--|:--|
| H1 (primary) | In class-incremental learning, replay with 10 and with 50 stored examples per class beats the best regulariser (EWC, chosen on validation data) | replay 10: +43.4 points (95% interval 41.5 to 45.2); replay 50: +64.7 points (63.3 to 66.0) | Supported |
| H2 | The advantage of replay over EWC is larger in class-incremental than in task-incremental learning | class-incremental +43.4 points, task-incremental -0.2 points; difference +43.5 points | Supported |
| H3 | The ranking of naive fine-tuning, EWC, SI and replay differs between the task- and class-incremental scenarios | rankings differ in 5 of 5 seeds | Supported |

| | Task-IL | Domain-IL | Class-IL |
|:--|--:|--:|--:|
| Naive fine-tuning | 95.3 | 61.2 | 19.9 |
| EWC | 98.4 | 79.4 | 19.9 |
| SI | 98.2 | 82.7 | 19.9 |
| Replay, 10 per class | 98.2 | 82.9 | **63.3** |
| Replay, 50 per class | 98.5 | 93.0 | **84.5** |
| Joint training (upper bound) | 99.5 | 98.3 | 97.7 |

<sub>Final average test accuracy (%) after five tasks, mean over five seeds.</sub>

- **When the model must choose among all classes, EWC and SI do nothing measurable.** They score exactly what naive fine-tuning scores (19.9%) at every penalty strength over nine orders of magnitude.
- Even one stored example per class (7.7 KiB) beats the regularisers in the class-incremental scenario.
- Low forgetting can mean no learning: in the domain-incremental scenario EWC forgets least but learns each new task to only 81.9%.
- Every verdict held over 20 seeds.

<p align="center"><img src="assets/final-accuracy.png" width="86%" alt="Final average accuracy by method and scenario."></p>
<p align="center"><sub>Final average accuracy by method and scenario.</sub></p>

### Original preregistration

The hypotheses, decision rules, sample size and analysis were written down and hashed before the confirmatory run.
The text between `FROZEN:BEGIN` and `FROZEN:END` in `PREREGISTRATION.md` is hashed together with its configuration
file using SHA-256, with line endings normalised to LF:

| Files | SHA-256 |
|:--|:--|
| `PREREGISTRATION.md` + `config.yaml` | <code>f0d913e5f866151d8b3996aab8f1c15c08b0db21f535fa55068a67ac35e48413</code> |

`python -m forgetgrid.cli hash` (from `src/`) recomputes this digest. A full run refuses to start if either file has changed.

## Reproduce

The results were produced with Python 3.14 and the exact versions in `requirements.txt`. Any recent laptop CPU; no GPU is used. The full session took 29.7 minutes for 744 runs.

```bash
git clone https://github.com/dspraneeth07/Penalties-Forgetting-Split-MNIST.git
cd Penalties-Forgetting-Split-MNIST
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Every block starts from the repository root. These steps need no GPU, no download and no new training: the analysis
is recomputed from the saved records in `results/` and matches the reported numbers exactly.

**1. Run the tests** <sub>(28 tests; 1 skipped until the dataset is downloaded)</sub>

```bash
python -m pytest tests -q
```

**2. Check the preregistration hash** <sub>(must match the digest recorded in `metadata.yaml`)</sub>

```bash
cd src
python -m forgetgrid.cli hash
```

**3. Recompute the confirmatory analysis from the saved runs** <sub>(prints the verdict for each preregistered hypothesis)</sub>

```bash
cd src
python -m forgetgrid.cli analyse --config ../config.yaml --out ../results/cpu-session-1
```

### Running the experiment again

A new run follows the same frozen protocol and decision rules, and refuses to start if the preregistration or its
configuration has changed.

**Download and audit the data** <sub>(downloads MNIST and checks every file against its published MD5)</sub>

```bash
cd src
python -m forgetgrid.cli audit
```

**Smoke test (about 3 minutes, supports no claim)**

```bash
cd src
python -m forgetgrid.cli run --config ../config.small.yaml --out ../results/smoke
python -m forgetgrid.cli analyse --config ../config.small.yaml --out ../results/smoke
```

**Full session**

```bash
cd src
python -m forgetgrid.cli run --config ../config.yaml --out ../results/my-session
python -m forgetgrid.cli analyse --config ../config.yaml --out ../results/my-session
python -m forgetgrid.cli figures --out ../results/my-session
python -m forgetgrid.cli posthoc --out ../results/my-session
python -m forgetgrid.cli dynamics --out ../results/my-session
```

| Output | Reproducible? |
|:--|:--|
| Data files and splits | Exactly: MD5 and SHA-256 are recorded in `results/data_audit.json` |
| Intervals and verdicts | Exactly, from the saved per-run results (fixed bootstrap seed) |
| Accuracies | Identical on the same hardware, library versions and thread count |
| Timings | Depend on the machine |

## Repository layout

```
Penalties-Forgetting-Split-MNIST/
├── src/                 # source code
│   └── forgetgrid/      # experiment pipeline; `cli.py` is the entry point
├── tests/               # unit, numerical and end-to-end tests
├── results/             # every session: raw measurements, run records, analysis outputs and figures
├── figures/             # figures produced by the package
├── assets/              # logo, photo and the figures shown in this README
├── PREREGISTRATION.md   # protocol; the FROZEN block was fixed before the confirmatory run
├── config.yaml          # preregistered configuration, hashed together with the frozen block
├── config.small.yaml    # small configuration for the smoke run
├── metadata.yaml        # recorded preregistration hashes and run provenance
├── requirements.txt     # exact package versions
├── CITATION.cff         # citation metadata
└── LICENSE              # Apache License 2.0
```

## Researcher

<table>
<tr>
<td width="168" align="center" valign="top">
<img src="assets/author.jpg" width="150" alt="Dhadi Sai Praneeth Reddy">
</td>
<td valign="top">

**Dhadi Sai Praneeth Reddy**<br>
B.Tech. student, Department of Computer Science and Engineering<br>
Vasavi College of Engineering, Hyderabad, India

Research on the measurement of general intelligence and its physical cost, energy-aware machine learning, agentic and multi-agent AI systems, cognitive security and sovereign language models. Every study is run under a preregistered protocol, and its code, raw measurements and analysis are released in full.

<a href="mailto:dspraneeth07@gmail.com">dspraneeth07@gmail.com</a> &nbsp;|&nbsp; <a href="https://orcid.org/0009-0002-1272-4666">ORCID 0009-0002-1272-4666</a> &nbsp;|&nbsp; <a href="https://dspraneeth07.in">dspraneeth07.in</a> &nbsp;|&nbsp; <a href="https://github.com/dspraneeth07">GitHub</a>

</td>
</tr>
</table>

## Citation

If you use this code or these results, please cite:

```bibtex
@misc{reddy2026penalties,
  author       = {Dhadi Sai Praneeth Reddy},
  title        = {Parameter Penalties Do Not Protect Old Classes: A Preregistered, Seed-Paired Replication of Catastrophic Forgetting on Split-MNIST},
  year         = {2026},
  howpublished = {\url{https://github.com/dspraneeth07/Penalties-Forgetting-Split-MNIST}},
  note         = {Code, data and preregistration}
}
```

Machine-readable metadata is in `CITATION.cff`.

## License

Code: Apache License 2.0 (`LICENSE`). Documentation, figures and results: CC BY 4.0.
