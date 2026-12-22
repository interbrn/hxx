"""Prepare identical temporal19 data/recipes and verify seed-0 architecture equivalence."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml
from spec import ROOT,RUN,MODELS,PRETRAINED,SPLIT_SHA,COUNTS,SOURCE_SHA
sys.path.insert(0,str(ROOT))
import torch
from ultralytics import YOLO
from verify_layout import verify_model

BATCH=Path(__file__).resolve().parent
env={**os.environ,'CUDA_VISIBLE_DEVICES':''}
torch.set_num_threads(2)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


for key,path in [('train.py',ROOT/'train.py'),('ultralytics/nn/tasks.py',ROOT/'ultralytics/nn/tasks.py'),('pretrained',PRETRAINED)]:assert sha(path)==SOURCE_SHA[key],key
inputs=BATCH/'inputs';inputs.mkdir(exist_ok=True)
rev=BATCH/'coco_reval';rev.mkdir(exist_ok=True)
old_rev=RUN/'temporal19_cross_p4_20261220/coco_reval'
shutil.copy2(old_rev/'reval.py',rev/'reval.py')
if not (rev/'vendor').exists():(rev/'vendor').symlink_to(old_rev/'vendor',target_is_directory=True)
uuids={i:subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip() for i in (1,2,3)}
assert all(u.startswith('GPU-') for u in uuids.values())
rows=['group\tgpu_index\tgpu_uuid\tfamily\tseed']; audits={};differences={};model_hashes={}

for family,spec in MODELS.items():
    data_original=json.loads((spec['folder']/'inputs'/f"{spec['args_name']}.args.json").read_text())
    original_yaml=yaml.safe_load(spec['model'].read_text())
    if spec['cross']:
        original_yaml['cross_layer_stages']=spec['cross']
    config=inputs/f'yolov8n_dual_{family}_ratio2.yaml'
    config.write_text(yaml.safe_dump(original_yaml,sort_keys=False));model_hashes[family]=sha(config)
    # Load the previous best only for structural verification. Training always uses COCO initialization.
    prior_path=spec['folder']/spec['parent']/'weights/best.pt'
    old=YOLO(str(prior_path)).model.float().cpu().eval()
    fresh=YOLO(str(config)).model.float().cpu().eval()
    old_audit=verify_model(old,family,forward=True,legacy=(family=='two_three_five'))
    new_audit=verify_model(fresh,family,forward=True)
    state=old.state_dict(); current=fresh.state_dict()
    assert set(state)==set(current) and all(state[k].shape==current[k].shape for k in state),family
    fresh.load_state_dict(state,strict=True)
    rng=torch.Generator().manual_seed(421)
    rgb=torch.rand(1,3,480,640,generator=rng);ir=torch.rand(1,3,240,320,generator=rng)
    with torch.inference_mode():
        a=old.forward_pair(rgb,ir)[0]; b=fresh.forward_pair(rgb,ir)[0]
    err=float((a-b).abs().max());assert err<1e-5,(family,err)
    del old,fresh,state,current
    audits[family]={'seed0_checkpoint':str(prior_path),'seed0_sha256':sha(prior_path),'seed0_layout':old_audit,'new_layout':new_audit,
                    'strict_state_load':True,'seed0_raw_replay_max_error':err}
    print('SEED0 STRUCTURE VERIFIED',family,old_audit['actual_sources'],new_audit['actual_sources'],'replay error',err,flush=True)
    original_data=yaml.safe_load(Path(data_original['data']).read_text())
    for role,digest in SPLIT_SHA.items():
        src=Path(original_data[role]); assert sha(src)==digest and len(src.read_text().splitlines())==COUNTS[role]
    for seed in (1,2):
        name=f'{family}_s{seed}'
        assert not (BATCH/name).exists()
        data=dict(original_data)
        for role,digest in SPLIT_SHA.items():
            target=inputs/f'{BATCH.name}_{name}_{role}.txt'
            shutil.copyfile(data[role],target);assert sha(target)==digest;data[role]=str(target)
        data_file=inputs/f'{name}.yaml';data_file.write_text(yaml.safe_dump(data,sort_keys=False))
        dry=subprocess.check_output(['bash',str(BATCH/'run_group.sh'),name,'check'],env=env,text=True)
        record=json.loads(dry[dry.index('{'):dry.rindex('}')+1])
        assert set(record)==set(data_original)
        diff={k:(data_original[k],record[k]) for k in record if data_original[k]!=record[k]}
        allowed={'data','model','name','seed'}|({'cross_layer_stages'} if family=='two_three_five' else set())
        assert set(diff)==allowed,(name,diff,allowed)
        assert record['cross_layer_stages']==spec['cross'] and record['upsample_ir_input']==spec['input_up'] and record['seed']==seed
        assert record['save_period']==1 and record['epochs']==100
        (inputs/f'{name}.args.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
        (inputs/f'{name}.layout.json').write_text(json.dumps(new_audit,indent=2)+'\n')
        differences[name]=diff
        rows.append(f"{name}\t{spec['gpu']}\t{uuids[spec['gpu']]}\t{family}\t{seed}")
        print('RECIPE VERIFIED',name,'GPU',spec['gpu'],'differences',list(diff),flush=True)

(BATCH/'gpu_map.tsv').write_text('\n'.join(rows)+'\n')
(BATCH/'preflight.json').write_text(json.dumps({'source_sha256':SOURCE_SHA,'split_sha256':SPLIT_SHA,'split_counts':COUNTS,'gpu_uuid':uuids,
    'model_sha256':model_hashes,'seed0_compatibility':audits,'recipe_differences':differences},indent=2)+'\n')
print('ALL EIGHT RUNS VERIFIED; GPU0 unused.',flush=True)
