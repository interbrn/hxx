"""Use the unchanged training entry with an assertion on the actual trainer model."""
import json
import os
import sys
import copy
from pathlib import Path

ROOT=Path('/home/huangxinxin/undergraduate-github').resolve()
sys.path.insert(0,str(ROOT))
import train
import torch
from verify_layout import verify_model

original=train.configure_auxiliary_losses


def checked_start(trainer, use_aux=False, aux_weight=.25):
    expected=os.environ['EXPECTED_CROSS_LAYOUT'].split()
    assert expected==['p3','p4']
    verify_model(trainer.model,expected)
    threads=torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        # Verify actual initialized trainer modules without changing their device, mode or parameters.
        actual=copy.deepcopy(trainer.model).float().cpu()
        result=verify_model(actual,expected,forward=True)
        del actual
    finally:
        torch.set_num_threads(threads)
    (Path(trainer.save_dir)/'layout_training.json').write_text(json.dumps(result,indent=2)+'\n')
    print('TRAINER MODEL LAYOUT VERIFIED',json.dumps(result['actual_sources']), 'forward:',result['forward_verified'],flush=True)
    original(trainer,use_aux,aux_weight)


train.configure_auxiliary_losses=checked_start
train.main()
