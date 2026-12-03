"""COCOeval small-fire AP on the internal validation set."""

from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import sys

DEFAULT_DEPS = (
    Path(__file__).resolve().parents[1] / "runs" / "detect" /
    "protocol_a_parallel_20261201_1829_95truyjo" / "diagnostics_p8uxff4i" / "eval_deps"
)


def coco_tools(extra_path=None):
    """Reuse the evaluation dependency previously installed for this project."""
    if extra_path:
        sys.path.insert(0, str(Path(extra_path).resolve()))
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ModuleNotFoundError as exc:
        if exc.name != "pycocotools" or extra_path or not (DEFAULT_DEPS / "pycocotools").is_dir():
            raise
        return coco_tools(DEFAULT_DEPS)
    return COCO, COCOeval


class SmallFireAP:
    """Use all fire boxes for COCO matching, then score the requested area range."""

    def __init__(self, max_area, extra_path=None):
        self.coco_class, self.evaluate_class = coco_tools(extra_path)
        self.max_area = max_area
        self.images = []
        self.annotations = []
        self.detections = []

    def add(self, truth, predictions):
        image_id = len(self.images) + 1
        self.images.append({"id": image_id})
        for x1, y1, x2, y2 in truth.tolist():
            width, height = x2 - x1, y2 - y1
            self.annotations.append({
                "id": len(self.annotations) + 1, "image_id": image_id, "category_id": 1,
                "bbox": [x1, y1, width, height], "area": width * height, "iscrowd": 0,
            })
        for x1, y1, x2, y2, score, _ in predictions.tolist():
            self.detections.append({
                "image_id": image_id, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
            })

    def metrics(self):
        truth = self.coco_class()
        truth.dataset = {
            "info": {}, "images": self.images, "annotations": self.annotations,
            "categories": [{"id": 1, "name": "fire"}],
        }
        with redirect_stdout(io.StringIO()):
            truth.createIndex()
            if self.detections:
                detected = truth.loadRes(self.detections)
            else:
                detected = self.coco_class()
                detected.dataset = {**truth.dataset, "annotations": []}
                detected.createIndex()
            evaluator = self.evaluate_class(truth, detected, "bbox")
            evaluator.params.areaRng = [[0, math.nextafter(float(self.max_area), 0.0)]]
            evaluator.params.areaRngLbl = ["small"]
            evaluator.evaluate()
            evaluator.accumulate()
        # Dimensions are IoU, recall, category, area, and max detections (100).
        precision = evaluator.eval["precision"][:, :, 0, 0, -1]
        ap75 = precision[5]
        ap75 = ap75[ap75 >= 0]
        overall = precision[precision >= 0]
        return {
            "small_fire_evaluator": "COCOeval",
            "small_fire_AP75": float(ap75.mean()) if ap75.size else None,
            "small_fire_AP50-95": float(overall.mean()) if overall.size else None,
        }
