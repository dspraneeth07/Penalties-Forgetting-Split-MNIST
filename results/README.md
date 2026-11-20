# results

| Path | Contents |
|---|---|
| `data_audit.json` | MNIST audit: shapes, class counts, duplicates, train/test overlap, MD5 and SHA-256 of the four files |
| `cpu-session-1/` | The preregistered session: `session.json` (environment, hashes, timing), `tuning_A.json`, `tuning_B.json`, `analysis.json`, `figures/`, and `runs/<group>/*.json` (one file per training run with its full accuracy matrix) |
| `attempt-0-crashed/` | The first session attempt, which crashed at its first tuning step (file-name collision); kept for the record |
| `session_console.txt` | Console output of the session |
| `results.csv` | One row per scenario and method: final average accuracy over seeds 0–4 |
