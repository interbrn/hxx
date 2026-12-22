"""Check all saved epochs, selected weight layout and seed."""
import csv,json,sys
from pathlib import Path
import yaml
from spec import desired_sources,MODELS

run=Path(sys.argv[1]);family=sys.argv[2];seed=int(sys.argv[3])
expected={f'epoch{i}.pt' for i in range(100)}
weights=run/'weights'; actual={p.name for p in weights.glob('epoch*.pt') if p.stat().st_size>0}
assert actual==expected,(expected-actual,actual-expected)
for n in ('best.pt','last.pt'):assert (weights/n).stat().st_size>0
with (run/'results.csv').open() as f:rows=list(csv.DictReader(f))
assert len(rows)==100 and [int(r['epoch']) for r in rows]==list(range(1,101))
args=yaml.safe_load((run/'args.yaml').read_text());assert args['seed']==seed and args['save_period']==1
for n in ('layout_training.json','layout_best.json'):
    a=json.loads((run/n).read_text());assert a['actual_sources']==desired_sources(family) and a['forward_verified'] and a['upsample_ir_input']==MODELS[family]['input_up']
best=max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
report={'family':family,'seed':seed,'epochs':100,'epoch_weights':100,'best_val_epoch':int(best['epoch']),
        'best_val_map50_95':float(best['metrics/mAP50-95(B)']),'weights_path':str(weights),'best_and_last_present':True}
(run/'archive_verification.json').write_text(json.dumps(report,indent=2)+'\n');print('ARCHIVE VERIFIED',json.dumps(report),flush=True)
