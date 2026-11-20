from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[2]
REPO = EXPERIMENT
CACHE = REPO / ".cache" / "ADV-001"
RESULTS = EXPERIMENT / "results"
