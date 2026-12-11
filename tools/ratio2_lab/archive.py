"""Read archived Protocol A contracts and create isolated run directories."""

import json
import subprocess
from pathlib import Path
from tempfile import mkdtemp

from tools.ratio2_ab_diagnostics import PROJECT_ROOT, load_data, write_json
from tools.run_ratio2_extensions import sha256, verify_data_contract
from ultralytics.nn.tasks import attempt_load_one_weight


OFFICIAL = PROJECT_ROOT / "runs/detect/protocol_a_test38_ki078tab"
RUNS = PROJECT_ROOT / "runs/detect/ratio2_lab"
TEST_LIST = PROJECT_ROOT / "splits/rgbt3m_protocol_a/test.txt"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_split(path):
    lines = [x.strip() for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if not lines or len(set(lines)) != len(lines):
        raise ValueError(f"Empty or duplicated split entries: {path}")
    return lines


class Archive:
    def __init__(self, group):
        self.group = group
        batch = read_json(OFFICIAL / "run_manifest.json")
        record = batch["weights"][group]
        self.weights = Path(record["path"]).resolve(strict=True)
        self.train_record = Path(record["training_manifest"]).resolve(strict=True)
        self.manifest = read_json(self.train_record)
        self.training = self.manifest["training"]
        self.config = Path(self.manifest["model_config"]).resolve(strict=True)
        self.data_config = Path(self.manifest["data_config"]).resolve(strict=True)
        self.data = load_data(self.data_config, Path(self.manifest["data_root"]).resolve(strict=True))
        verify_data_contract(self.data, self.manifest["resolved_data"])
        self.split_hashes = {split: sha256(self.data[split]) for split in ("train", "val")}

        detail_path = OFFICIAL / group / "run_manifest.json"
        if detail_path.is_file():
            expected = read_json(detail_path)["detector"]["split_sha256"]
            if expected != self.split_hashes:
                raise ValueError(f"{group} train/val lists differ from the official archive.")
        self.weights_sha256 = sha256(self.weights)
        if self.weights_sha256 != record["sha256"]:
            raise ValueError(f"Archived weights for {group} have changed.")
        if self.data.get("names") != {0: "fire", 1: "person"}:
            raise ValueError(f"{group} has an unexpected class mapping.")
        self.initialization = self.train_record.parent.parent / "shared_initialization.pt"
        parent_manifest = self.initialization.parent / "comparison_manifest.json"
        self.initialization_sha256 = sha256(self.initialization) if self.initialization.is_file() else None
        if parent_manifest.is_file() and self.initialization_sha256:
            expected = read_json(parent_manifest)["initialization_file_sha256"]
            if self.initialization_sha256 != expected:
                raise ValueError(f"Archived starting weights for {group} have changed.")

    def evaluation_data(self, split, output, ratio=2):
        """Retain training transforms and bind the exact requested validation/test list."""
        if split not in {"val", "test"}:
            raise ValueError(f"Unsupported evaluation split: {split}")
        data = {
            **self.data,
            "cache_dir": str(output / "cache"),
            "resolution_ratio": ratio,
            "ir_size": [480 // ratio, 640 // ratio],
        }
        if split == "test":
            batch = read_json(OFFICIAL / "run_manifest.json")
            rows = set(read_split(TEST_LIST))
            if len(rows) != 3366 or sha256(TEST_LIST) != batch["test_sha256"]:
                raise ValueError("Official test does not match the archived 3,366 pairs.")
            if any(rows.intersection(read_split(data[key])) for key in ("train", "val")):
                raise ValueError("Official test overlaps train or val.")
            data["test"] = str(TEST_LIST)
        return data

    def receipt(self):
        return {
            "group": self.group,
            "weights": str(self.weights),
            "weights_sha256": self.weights_sha256,
            "training_manifest": str(self.train_record),
            "split_sha256": self.split_hashes,
            "initialization_sha256": self.initialization_sha256,
        }

    def compatible_with(self, other):
        fields = ("path", "names", "rgb_dir", "thermal_dir", "label_dir", "ir_size", "ir_interpolation")
        if self.split_hashes != other.split_hashes or any(self.data.get(k) != other.data.get(k) for k in fields):
            raise ValueError(f"{self.group} and {other.group} do not share the input/data contract.")


def load_detector(path, device, *, fuse=True):
    model, _ = attempt_load_one_weight(str(Path(path).resolve(strict=True)), device=device, fuse=fuse)
    if model.names != {0: "fire", 1: "person"} or model.resolution_ratio not in (1, 2):
        raise ValueError("Expected a Protocol A dual-stream fire/person checkpoint.")
    if tuple(map(int, model.stride)) != (4, 8, 16, 32):
        raise ValueError("Expected four detection grids at strides 4/8/16/32.")
    return model.eval()


def make_run(experiment, phase, root=RUNS):
    parent = Path(root).expanduser().resolve() / experiment
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"{phase}_", dir=parent))
    print(f"Output: {output}", flush=True)
    return output


def save_receipt(output, exp, archive, **metadata):
    write_json(output / "run_manifest.json", {
        "number": exp.number,
        "group": exp.name,
        "kind": exp.kind,
        "changes": exp.changes,
        "reference": archive.receipt(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=PROJECT_ROOT, text=True).splitlines(),
        "lab_source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "test_list_sha256": sha256(TEST_LIST) if metadata.get("split") == "test" else None,
        **metadata,
    })
