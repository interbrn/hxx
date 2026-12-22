"""Verify actual Trainer source routes, augmentation parameters, and paired transforms before training."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

from spec import ROOT,MODELS,GEOMETRY,SPLIT_SHA,COMPARE_KEYS,PRETRAINED
sys.path.insert(0,str(ROOT))
import torch
import yaml
import train_oldgeom as train
from ultralytics.data.augment import RandomPerspective
from verify_layout import verify_model

original=train.configure_auxiliary_losses


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def all_perspectives(value,seen=None):
    if seen is None:seen=set()
    if value is None or id(value) in seen:return []
    seen.add(id(value));found=[value] if isinstance(value,RandomPerspective) else []
    for attr in ('transforms','pre_transform'):
        child=getattr(value,attr,None)
        if isinstance(child,(list,tuple)):
            for item in child:found.extend(all_perspectives(item,seen))
        elif child is not None:found.extend(all_perspectives(child,seen))
    return found


def checked_start(trainer,use_aux=False,aux_weight=.25):
    group=os.environ['EXPECTED_GROUP'];spec=MODELS[group]
    assert not use_aux
    reference=yaml.safe_load((spec['folder']/spec['parent']/'args.yaml').read_text())
    actual=vars(trainer.args)
    for key in COMPARE_KEYS:
        expected=GEOMETRY.get(key,reference[key]);assert actual[key]==expected,(key,actual[key],expected)
    assert sha(actual['pretrained'])==sha(PRETRAINED)
    assert all(sha(trainer.data[role])==digest for role,digest in SPLIT_SHA.items())
    transforms=all_perspectives(trainer.train_loader.dataset.transforms)
    assert transforms,'missing RandomPerspective in real TRAIN pipeline'
    actual_aug=[{k:getattr(t,k) for k in (*GEOMETRY,'translate','scale')} for t in transforms]
    assert all(all(v[k]==GEOMETRY[k] for k in GEOMETRY) and v['translate']==.05 and v['scale']==.15 for v in actual_aug),actual_aug
    verify_model(trainer.model,group)
    threads=torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        clone=copy.deepcopy(trainer.model).float().cpu()
        audit=verify_model(clone,group,forward=True)
        del clone
    finally:
        torch.set_num_threads(threads)
    save=Path(trainer.save_dir)
    (save/'layout_training.json').write_text(json.dumps(audit,indent=2)+'\n')
    (save/'actual_geometry.json').write_text(json.dumps({'configured':GEOMETRY,'actual_perspectives':actual_aug,'data_sha256':SPLIT_SHA,
        'all_other_checked_args_match':True,'reference_args':str(spec['folder']/spec['parent']/'args.yaml')},indent=2)+'\n')
    print('TRAINER RECIPE AND LAYOUT VERIFIED',group,json.dumps(audit['actual_sources']),json.dumps(actual_aug),flush=True)
    original(trainer,use_aux,aux_weight)


train.configure_auxiliary_losses=checked_start
train.main()
