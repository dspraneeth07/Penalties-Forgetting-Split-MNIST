# Preregistration: ADV-001 ForgetGrid

| | |
|---|---|
| State | Frozen |
| Frozen at | 2026-11-17 |
| sha256 | Recorded in `metadata.yaml` (`preregistration.sha256`) |

The text between the FROZEN markers, together with `config.yaml`, is hashed. After freezing, this block is never edited; any change is reported as a deviation in RESULTS.md. `python -m forgetgrid.cli run` refuses to start a full run if the hash does not match.

<!-- FROZEN:BEGIN -->
## Research questions

- RQ1. Does the ranking of naive fine-tuning, EWC, SI and experience replay change across task-, domain- and class-incremental Split-MNIST?
- RQ2. How small can a replay buffer be (examples per class) before replay loses its advantage over the best regulariser in class-incremental learning?
- RQ3. How much of the regularisers' accuracy depends on choosing hyperparameters with access to all five tasks?

## Hypotheses and decision rules

Unit of analysis: one seed, that is, one full training stream. Every comparison is paired by seed: methods with the same seed share the initial weights and the minibatch order. For each paired difference two 95% intervals are computed over seeds: a percentile bootstrap of the mean (10,000 resamples) and a Student t interval with n−1 degrees of freedom. A hypothesis is **supported** if both intervals lie above zero, **refuted** if both lie below zero, and **inconclusive** otherwise. A non-significant difference is never read as equivalence.

**H1.** In class-IL, experience replay with 10 and with 50 stored examples per class reaches higher final average accuracy than the best regulariser. The best regulariser (EWC or SI) is the one with the higher validation score under tuning protocol A; it is not chosen on test data. Supported if the paired difference is supported for both buffer sizes; refuted if it is refuted for either; inconclusive otherwise. The ledger's literal rule ("refuted if the interval includes zero") is reported beside the verdict.

**H2.** The advantage of replay (10 per class) over EWC is larger in class-IL than in task-IL. Statistic: per seed, D = (replay − EWC) in class-IL minus (replay − EWC) in task-IL. Decision rule on D as above.

**H3.** The ranking of {naive, EWC, SI, replay with 10 per class} by final average accuracy differs between task-IL and class-IL. Supported if the per-seed rankings differ (Kendall τ < 1) in at least 80% of seeds; refuted if they differ in at most 20%; inconclusive otherwise.

## Primary outcome

Final average test accuracy over all five tasks after training on task 5.

Secondary: average forgetting (mean over tasks 1–4 of the best earlier accuracy minus the final accuracy), backward transfer, the average-accuracy curve after each task, wall-clock time, and buffer memory in bytes.

Practical threshold: a class-IL difference of at least 5 percentage points with both intervals excluding zero.

## Design

- Data: MNIST from the four official IDX files, verified by MD5. Five tasks: digits (0,1), (2,3), (4,5), (6,7), (8,9). From each task's official training rows, 10% (stratified by digit, fixed split seed 20261117) is held out for validation. The official test set is used only for reporting.
- Network: MLP 784–400–400–out with ReLU. Outputs: 10 units read two at a time by task (task-IL); 2 units (domain-IL, label = digit mod 2); 10 units with only the classes seen so far active (class-IL).
- Training: Adam, batch 128, 5 epochs per task, optimizer state reset at each task. Learning rate from {10⁻³, 10⁻⁴}, chosen per scenario on naive fine-tuning and then used for every method in that scenario.
- Methods: naive fine-tuning; joint training on all tasks (upper bound, not continual); EWC with a separate penalty per finished task, (λ/2)·Σ F_i(θ_i − θ*_i)², expected diagonal Fisher from 1,000 training examples with labels sampled from the model; SI with damping ξ = 0.1 and penalty c·Σ Ω_i(θ_i − θ*_i)², path integral from the unregularised task-loss gradient; experience replay with a class-balanced buffer of m ∈ {1, 5, 10, 50} random training examples per class, filled at the end of each task, where each step adds a replay batch of 128 and the loss is (1/t)·L_current + (1 − 1/t)·L_replay on task t.
- Tuning: seed 1000 (never an evaluation seed), validation data only. λ ∈ {10⁰, …, 10⁹}; c ∈ {10⁻², …, 10⁴}. Protocol A (ledger default): score = mean validation accuracy over all five tasks after task 5. Protocol B (leakage-free variant): only tasks 1–2 are trained, scored after task 2. The main grid uses protocol A. Ties go to the smaller value. A value chosen at the edge of a grid is reported.
- Evaluation seeds 0–4: 8 configurations (naive, joint, EWC, SI, replay m = 1, 5, 10, 50) × 3 scenarios × 5 seeds.

## Ablations

1. Buffer size 1/5/10/50 per class (in the main grid; answers RQ2).
2. EWC and SI with protocol-B hyperparameters, paired against protocol A (answers RQ3).
3. Shuffled task order (3, 0, 4, 1, 2) for naive, EWC, SI and replay-10.
4. One epoch per task instead of five, for the same four methods.

## Multiple comparisons

Replay-10 against EWC is tested in each of the three scenarios, and the p-values are Holm-adjusted across scenarios. Bootstrap and t p-values are both reported.

## Robustness extension

Seeds 5–19 are run for the main grid after seeds 0–4. The verdicts above are computed on seeds 0–4. The same statistics on all 20 seeds are reported as a robustness check, because a bootstrap over 5 values gives intervals that are too narrow.

## Validity checks (no verdict if either fails)

- Joint training reaches mean class-IL accuracy of at least 0.95.
- Naive fine-tuning shows class-IL average forgetting above 0.2.

## Exclusions and stopping

No run is dropped after its outcome is seen. Failed runs are reported. The analysis is run once, on the completed session.

## Known limitations, stated in advance

MNIST is easy and saturates; results may not transfer to harder streams. Five seeds limit statistical power. Variation is over initialisation and batch order on a fixed test set, not over data sets. Protocol A uses future-task information, as is common in this literature.
<!-- FROZEN:END -->

## Deviations from the ledger draft, decided before freezing

| | Ledger draft | This protocol | Why |
|---|---|---|---|
| D1 | λ ∈ {1…10⁴}, c ∈ {0.1, 1, 10} | Wider grids containing the ledger's | The useful scale depends on Fisher normalisation; a too-narrow grid would make EWC and SI look like naive by construction |
| D2 | "Refuted if the CI includes 0" | Three-way verdict, two intervals | A non-significant difference is not evidence against a hypothesis; the ledger's rule is still reported |
| D3 | Reservoir buffer | Class-balanced random buffer filled per task | Tasks arrive as fixed sets, so per-class quotas are exact and comparable across m |
| D4 | Avalanche library | Own implementation | Short, auditable code with no extra dependency |
| D5 | 5 seeds | 5 preregistered seeds plus 15 robustness seeds | Cheap on CPU and corrects the small-sample interval problem without changing the verdict rule |
| D6 | H3 not in the ledger | H3 added from RQ1 | Makes RQ1 testable |
