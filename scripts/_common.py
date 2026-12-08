import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
SETTINGS = json.load(open(Path(__file__).resolve().parent.parent / "configs" / "experiment_settings.json"))
RESULTS = Path(__file__).resolve().parent.parent / "results"; RESULTS.mkdir(exist_ok=True)
def save(name, obj): (RESULTS / name).write_text(json.dumps(obj, indent=2)); print("saved", RESULTS / name)
