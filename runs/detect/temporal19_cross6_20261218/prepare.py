"""Prepare six temporal19 cross-layer variants. Never starts training."""
import hashlib
import json
import shutil
import subprocess
import sys
import os
from pathlib import Path

import yaml


REPO = Path('/home/huangxinxin/undergraduate-github').resolve()
OLD = REPO / 'runs/detect/temporal19_20261215_223002_WyTgo4x7'
BATCH = Path(__file__).resolve().parent
PRETRAINED = Path('/mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt')
GROUPS = {
    'two': (['p2'], 0),
    'three': (['p3'], 1),
    'two_three': (['p2', 'p3'], 2),
    'two_three_four': (['p2', 'p3', 'p4'], 3),
    'two_five': (['p2', 'p5'], 1),
    'two_four': (['p2', 'p4'], 0),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original = json.loads((OLD/'inputs/temporal_cross_all.args.json').read_text())
    original_model = yaml.safe_load((REPO/'configs/yolov8n_dual_cross_all_ratio2.yaml').read_text())
    original_data = yaml.safe_load((OLD/'inputs/temporal_cross_all.yaml').read_text())
    assert original_model['fusion_type'] == 'cross_layer_concat'
    expected = dict(train=('60349997fecdb2a4d664a21713ffe58440923b02c61e1f33f0ebf030c45eb70a', 6518),
                    val=('0fd62eca90bdaa7e7f0cc72a4144b80ec0306727c3ddabc7ddcb5491d972ef24', 2799),
                    test=('6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e', 1713))
    assert sha(REPO/'train.py') == 'd582e3242a0c131b601344a55cd27b0bc0517b01c03d4213214a81fca9ba5978'
    assert sha(REPO/'ultralytics/nn/tasks.py') == '0906abe3ab6a8e94fc8c6790dbded165abd25cb9bf48dacac34a0bf31e7667b3'
    assert sha(PRETRAINED) == 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
    inputs = BATCH/'inputs'
    inputs.mkdir(exist_ok=False)
    for split, (digest, count) in expected.items():
        source = Path(original_data[split])
        assert sha(source) == digest and len(source.read_text().splitlines()) == count
    gpu_rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    gpu = dict(tuple(field.strip() for field in line.split(',')) for line in gpu_rows.splitlines())
    rows = ['group\tgpu_index\tgpu_uuid\tcross_layer_stages']
    for name, (stages, index) in GROUPS.items():
        assert str(index) in gpu
        architecture = {**original_model, 'cross_layer_stages': stages}
        model = inputs/f'yolov8n_dual_{name}_ratio2.yaml'
        model.write_text(yaml.safe_dump(architecture, sort_keys=False))
        data = dict(original_data)
        for split in expected:
            target = inputs/f'{BATCH.name}_{name}_{split}.txt'
            shutil.copyfile(original_data[split], target)
            assert sha(target) == expected[split][0]
            data[split] = str(target)
        data_yaml = inputs/f'{name}.yaml'
        data_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
        rows.append(f'{name}\t{index}\t{gpu[str(index)]}\t{",".join(stages)}')
    (BATCH/'gpu_map.tsv').write_text('\n'.join(rows)+'\n')
    rev = BATCH/'coco_reval'
    rev.mkdir(exist_ok=False)
    shutil.copy2(OLD/'coco_reval/reval.py', rev/'reval.py')
    (rev/'vendor').symlink_to(OLD/'coco_reval/vendor', target_is_directory=True)
    # Dry-run the exact training command without exposing any GPU. Compare all
    # recipe fields against the archived D run, allowing only intended changes.
    allowed = {'data', 'model', 'name', 'cross_layer_stages'}
    for name, (stages, _) in GROUPS.items():
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
        raw = subprocess.check_output(['bash', str(BATCH/'run_group.sh'), name, 'check'], env=env, text=True)
        record = json.loads(raw[raw.index('{'):raw.rindex('}')+1])
        assert record['cross_layer_stages'] == stages and record['name'] == name
        assert set(record) == set(original), (name, set(record)^set(original))
        diffs = {key: (original[key], record[key]) for key in original if original[key] != record[key]}
        assert set(diffs) <= allowed, (name, diffs)
        (inputs/f'{name}.args.json').write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n')
        print(name, 'checked', stages, flush=True)
    print('Six configurations checked against archived D. All input splits identical. No training started.')


if __name__ == '__main__':
    main()
