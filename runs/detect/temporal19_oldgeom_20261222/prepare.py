"""Prepare a separate train.py variant with only the old geometry enabled for temporal19."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

from spec import ROOT,RUN,PRETRAINED,SPLIT_SHA,COUNTS,GEOMETRY,MODELS
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.augment import RandomPerspective

BATCH=Path(__file__).resolve().parent
PREVIOUS=RUN/'temporal19_multiseed_20261221'
torch.set_num_threads(2)
env={**os.environ,'CUDA_VISIBLE_DEVICES':''}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


source=(ROOT/'train.py').read_text()
anchor='        if not holdout:\n            augmentation.update(degrees=8.0, shear=2.0, perspective=0.0003)'
assert source.count(anchor)==1
root_line='PROJECT_ROOT = Path(__file__).resolve().parent'
assert source.count(root_line)==1
patched=source.replace(root_line, f'PROJECT_ROOT = Path({str(ROOT)!r}).resolve()\nimport sys\nsys.path.insert(0, str(PROJECT_ROOT))')
patched=patched.replace(anchor,'        if not holdout or data.get("protocol") == "rgbt3m_temporal":\n            augmentation.update(degrees=8.0, shear=2.0, perspective=0.0003)')
entry=BATCH/'train_oldgeom.py'
entry.write_text(patched)
compile(patched,str(entry),'exec')
source_sha={'train.py':sha(ROOT/'train.py'),'isolated_train_oldgeom.py':sha(entry),'tasks.py':sha(ROOT/'ultralytics/nn/tasks.py'),
            'augment.py':sha(ROOT/'ultralytics/data/augment.py'),'dataset.py':sha(ROOT/'ultralytics/data/dataset.py'),'COCO':sha(PRETRAINED)}
assert source_sha['COCO']=='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
shutil.copy2(PREVIOUS/'verify_layout.py',BATCH/'verify_layout.py')
from verify_layout import verify_model

# Numeric RGB/IR and bounding-box synchronization using the real augmentation code.
check_transform=RandomPerspective(**GEOMETRY,translate=.05,scale=.15)
cv2.setNumThreads(0)
image=np.random.default_rng(183).integers(0,256,(480,640,3),dtype=np.uint8)
paired=np.concatenate([image,image],axis=2)
boxes=np.array([[96.,78.,116.,104.],[350.,205.,430.,303.]],dtype=np.float32)
max_label_error=0.;max_image_error=0
for seed in range(8):
    random.seed(seed);check_transform.size=(640,480)
    output,M,scale=check_transform.affine_transform(paired,(0,0))
    expected=cv2.warpPerspective(image,M,dsize=(640,480),borderValue=(114,114,114))
    max_image_error=max(max_image_error,int(np.abs(output[:,:,:3].astype(int)-output[:,:,3:].astype(int)).max()),
                        int(np.abs(output[:,:,:3].astype(int)-expected.astype(int)).max()))
    assert np.array_equal(output[:,:,:3],output[:,:,3:]) and np.array_equal(output[:,:,:3],expected)
    truth=check_transform.apply_bboxes(boxes.copy(),M)
    corners=np.stack((boxes[:,[0,1]],boxes[:,[2,1]],boxes[:,[2,3]],boxes[:,[0,3]]),1)
    homogeneous=np.concatenate([corners,np.ones((*corners.shape[:2],1),dtype=np.float32)],axis=2)
    converted=homogeneous@M.T;converted=converted[:,:,:2]/converted[:,:,2:3]
    expected_boxes=np.concatenate([converted.min(1),converted.max(1)],1)
    error=float(np.max(np.abs(truth-expected_boxes)));max_label_error=max(max_label_error,error)
    assert error<1e-3,(seed,error)
aug_audit={'seeds':8,'geometric_params':GEOMETRY,'max_rgb_ir_pixel_deviation':max_image_error,'max_bbox_corner_error_px':max_label_error,
           'same_matrix_verified':True,'note':'identical synthetic modalities; real RandomPerspective and its box transform; full-size perspective branch'}
(BATCH/'paired_geometry_verification.json').write_text(json.dumps(aug_audit,indent=2)+'\n')
print('PAIRED GEOMETRY VERIFIED',json.dumps(aug_audit),flush=True)

inputs=BATCH/'inputs';inputs.mkdir(exist_ok=False)
rev=BATCH/'coco_reval';rev.mkdir(exist_ok=False)
old_rev=RUN/'temporal19_cross_p4_20261220/coco_reval'
shutil.copy2(old_rev/'reval.py',rev/'reval.py')
(rev/'vendor').symlink_to(old_rev/'vendor',target_is_directory=True)
uuids={i:subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip() for i in (2,3)}
rows=['group\tgpu_index\tgpu_uuid'];audits={}
for name,spec in MODELS.items():
    assert not (BATCH/name).exists()
    previous=json.loads((spec['folder']/'inputs'/f"{spec['parent']}.args.json").read_text())
    original_model=Path(previous['model'])
    target_model=inputs/f'yolov8n_dual_{name}_ratio2.yaml'
    shutil.copyfile(original_model,target_model)
    assert sha(target_model)==sha(original_model)
    prior_path=spec['folder']/spec['parent']/'weights/best.pt'
    old=YOLO(str(prior_path)).model.float().cpu().eval()
    fresh=YOLO(str(target_model)).model.float().cpu().eval()
    old_layout=verify_model(old,name,forward=True); new_layout=verify_model(fresh,name,forward=True)
    state=old.state_dict(); current=fresh.state_dict()
    assert set(state)==set(current) and all(state[k].shape==current[k].shape for k in state)
    fresh.load_state_dict(state,strict=True)
    rng=torch.Generator().manual_seed(421);rgb=torch.rand(1,3,480,640,generator=rng);ir=torch.rand(1,3,240,320,generator=rng)
    with torch.inference_mode():a=old.forward_pair(rgb,ir)[0];b=fresh.forward_pair(rgb,ir)[0]
    error=float((a-b).abs().max());assert error<1e-5,(name,error)
    del old,fresh,state,current
    data=yaml.safe_load(Path(previous['data']).read_text())
    assert data['protocol']=='rgbt3m_temporal'
    for split,digest in SPLIT_SHA.items():
        src=Path(data[split]);assert sha(src)==digest and len(src.read_text().splitlines())==COUNTS[split]
        dst=inputs/f'{BATCH.name}_{name}_{split}.txt';shutil.copyfile(src,dst);assert sha(dst)==digest;data[split]=str(dst)
    (inputs/f'{name}.yaml').write_text(yaml.safe_dump(data,sort_keys=False))
    dry=subprocess.check_output(['bash',str(BATCH/'run_group.sh'),name,'check'],env=env,text=True)
    record=json.loads(dry[dry.index('{'):dry.rindex('}')+1]);assert set(record)==set(previous)
    diff={k:(previous[k],record[k]) for k in record if previous[k]!=record[k]}
    assert set(diff)=={'name','data','model',*GEOMETRY},(name,diff)
    assert all(record[k]==v for k,v in GEOMETRY.items())
    assert record['cross_layer_stages']==spec['cross'] and record['seed']==0 and record['epochs']==100
    (inputs/f'{name}.args.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    (inputs/f'{name}.layout.json').write_text(json.dumps(new_layout,indent=2)+'\n')
    audits[name]={'reference_checkpoint':str(prior_path),'reference_sha256':sha(prior_path),'model_yaml_sha256':sha(target_model),
                  'old_layout':old_layout,'new_layout':new_layout,'strict_state_load':True,'reference_raw_replay_error':error,'recipe_differences':diff}
    rows.append(f"{name}\t{spec['gpu']}\t{uuids[spec['gpu']]}")
    print('MODEL AND RECIPE VERIFIED',name,new_layout['actual_sources'],'replay',error,'differences',list(diff),flush=True)
(BATCH/'gpu_map.tsv').write_text('\n'.join(rows)+'\n')
(BATCH/'preflight.json').write_text(json.dumps({'source_sha256':source_sha,'split_sha256':SPLIT_SHA,'split_counts':COUNTS,'gpu_uuid':uuids,
    'geometry_verification':aug_audit,'models':audits},indent=2)+'\n')
print('ALL TWO RUNS VERIFIED',flush=True)
