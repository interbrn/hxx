"""Save full-precision predictions from the existing fixed-weight P5 experiment."""

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path("/home/huangxinxin/undergraduate-github")
ORIGINAL = ROOT / "runs/detect/p5_neck_intervention_20261219/run.py"
OUTPUT = ORIGINAL.parent / "ultralytics_replay_20261222"
sys.path.insert(0, str(ROOT))
sys.argv = [str(ORIGINAL), "--gpu", "0", "--output", str(OUTPUT)]
spec = importlib.util.spec_from_file_location("archived_p5_replay", ORIGINAL)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def save_predictions(images, annotations, predictions, condition, head_subset):
    truth = {
        "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "fire"}, {"id": 2, "name": "person"}],
    }
    (OUTPUT / "ground_truth.json").write_text(json.dumps(truth), encoding="utf-8")
    subset = head_subset.replace("-", "_")
    path = OUTPUT / f"{condition}_{subset}_pred.json"
    path.write_text(json.dumps(predictions), encoding="utf-8")
    return []


# The archived feature and detection intervention remains the same. Only its
# output adapter changes, and fitting auxiliary feature probes is unnecessary.
module.fixed_probe = lambda *args: None
module.eval_coco = save_predictions
module.main()
