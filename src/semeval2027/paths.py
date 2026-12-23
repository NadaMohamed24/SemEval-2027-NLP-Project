"""Repository locations (the package is used from an editable install of this repo)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
OUTPUTS = ROOT / "outputs"
TASK = DATA / "external" / "SemEval-2027-Task-2-DiCo-NLI"
HANDOFF = OUTPUTS / "handoff" / "handoff_for_teammate"
TASK_URL = "https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git"
TASK_COMMIT = "2c3e909bfa263a583976d30e2f3fcfc43fedff20"
