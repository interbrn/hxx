"""Prepare exactly P3+P4 using the already corrected temporal19 configuration."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT=Path('/home/huangxinxin/undergraduate-github').resolve()
PREV=ROOT/'runs/detect/temporal19_cross3_fixed_20261219'
BATCH=Path(__file__).resolve().parent
NAME='three_four'
STAGES=['p3','p4']
PRETRAINED=Path('/mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt')
HASHES={
    'train': '60349997fecdb2a4d664a21713ffe58440923b02c61e1f33f0ebf030c45eb70a',
    'val': '0fd62eca90bdaa7e7f0cc72a4144b80ec0306727c3ddabc7ddcb5491d972ef24',
    'test': '6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e',
}
COUNTS={'train':6518,'val':2799,'test':1713}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


assert not (BATCH/NAME).exists(), 'Existing training run'
archived=json.loads((PREV/'source_sha256.json').read_text())
for name,path in [('train.py',ROOT/'train.py'),('ultralytics/nn/tasks.py',ROOT/'ultralytics/nn/tasks.py'),('pretrained',PRETRAINED)]:
    assert sha(path)==archived[name], (name,sha(path),archived[name])

inputs=BATCH/'inputs'
inputs.mkdir(exist_ok=True)
model=yaml.safe_load((PREV/'inputs/yolov8n_dual_two_four_fixed_ratio2.yaml').read_text())
assert model['fusion_type']=='cross_layer_concat' and model['cross_layer_stages']==['p2','p4']
model['cross_layer_stages']=STAGES
model_path=inputs/f'yolov8n_dual_{NAME}_ratio2.yaml'
model_path.write_text(yaml.safe_dump(model,sort_keys=False))
data=yaml.safe_load((PREV/'inputs/two_four_fixed.yaml').read_text())
for split,digest in HASHES.items():
    source=Path(data[split])
    assert sha(source)==digest and len(source.read_text().splitlines())==COUNTS[split]
    target=inputs/f'{BATCH.name}_{NAME}_{split}.txt'
    shutil.copyfile(source,target)
    assert sha(target)==digest
    data[split]=str(target)
data_path=inputs/f'{NAME}.yaml'
data_path.write_text(yaml.safe_dump(data,sort_keys=False))

gpu=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
assert gpu.startswith('GPU-')
(BATCH/'gpu_map.tsv').write_text(f'group\tgpu_index\tgpu_uuid\tcross_layer_stages\n{NAME}\t3\t{gpu}\tp3,p4\n')
rev=BATCH/'coco_reval'
rev.mkdir(exist_ok=True)
shutil.copy2(PREV/'coco_reval/reval.py',rev/'reval.py')
if not (rev/'vendor').exists():
    (rev/'vendor').symlink_to(PREV/'coco_reval/vendor',target_is_directory=True)

env={**os.environ,'CUDA_VISIBLE_DEVICES':''}
raw=subprocess.check_output(['bash',str(BATCH/'run_group.sh'),NAME,'check'],env=env,text=True)
record=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
original=json.loads((PREV/'inputs/two_four_fixed.args.json').read_text())
assert set(record)==set(original)
diffs={key:(original[key],record[key]) for key in original if original[key]!=record[key]}
assert set(diffs)=={'data','model','name','cross_layer_stages'},diffs
assert record['cross_layer_stages']==STAGES and record['name']==NAME and record['save_period']==1
(inputs/f'{NAME}.args.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
subprocess.run([sys.executable,str(BATCH/'verify_layout.py'),'--model',str(model_path),'--expected',*STAGES,
                '--out',str(inputs/f'{NAME}.layout.json'),'--forward'],env=env,check=True)
(BATCH/'preflight.json').write_text(json.dumps({'name':NAME,'physical_gpu':3,'gpu_uuid':gpu,'source_sha256':archived,
                                                'split_sha256':HASHES,'split_counts':COUNTS,'recipe_differences':diffs,
                                                'model_sha256':sha(model_path),'expected_ir_sources':{'p2':'p2','p3':'p2','p4':'p3','p5':'p5'}},indent=2)+'\n')
print('Exact previous recipe and splits verified; only p3,p4 cross. Ready for physical GPU 3.',flush=True)
