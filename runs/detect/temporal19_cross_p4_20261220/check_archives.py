"""Verify all 100 archived epoch checkpoints and the selected model's layout."""
import csv
import json
from pathlib import Path
import sys

run=Path(sys.argv[1])
weights=run/'weights'
expected={f'epoch{i}.pt' for i in range(100)}
actual={path.name for path in weights.glob('epoch*.pt') if path.stat().st_size>0}
assert actual==expected,(sorted(expected-actual),sorted(actual-expected))
for name in ('best.pt','last.pt'):
    assert (weights/name).stat().st_size>0
with (run/'results.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==100 and [int(row['epoch']) for row in rows]==list(range(1,101))
for name in ('layout_training.json','layout_best.json'):
    audit=json.loads((run/name).read_text())
    assert audit['actual_sources']=={'p2':'p2','p3':'p3','p4':'p3','p5':'p5'} and audit['forward_verified']
best=max(rows,key=lambda row:float(row['metrics/mAP50-95(B)']))
report={'epochs':100,'epoch_weights':100,'best_val_epoch':int(best['epoch']),'best_val_map50_95':float(best['metrics/mAP50-95(B)']),
        'weights_path':str(weights),'best_and_last_present':True}
(run/'archive_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print('ARCHIVE VERIFIED',json.dumps(report),flush=True)
