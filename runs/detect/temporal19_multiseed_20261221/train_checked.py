"""Verify the actual initialized trainer model and then call the unchanged training routine."""
import copy
import json
import os
import sys
from pathlib import Path

from spec import ROOT
sys.path.insert(0,str(ROOT))
import train
import torch
from verify_layout import verify_model

original=train.configure_auxiliary_losses


def checked_start(trainer,use_aux=False,aux_weight=.25):
    family=os.environ['EXPECTED_FAMILY']
    verify_model(trainer.model,family)
    nthreads=torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        actual=copy.deepcopy(trainer.model).float().cpu()
        result=verify_model(actual,family,forward=True)
        del actual
    finally:
        torch.set_num_threads(nthreads)
    (Path(trainer.save_dir)/'layout_training.json').write_text(json.dumps(result,indent=2)+'\n')
    print('TRAINER MODEL LAYOUT VERIFIED',family,json.dumps(result['actual_sources']),'forward:',result['forward_verified'],flush=True)
    original(trainer,use_aux,aux_weight)


train.configure_auxiliary_losses=checked_start
train.main()
