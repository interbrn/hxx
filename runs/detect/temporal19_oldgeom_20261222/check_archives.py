"""Verify full weight history, selected layout and actual augmentation recipe."""
import csv
import json
import sys
from pathlib import Path
from spec import MODELS,GEOMETRY,SPLIT_SHA,desired_sources

group=sys.argv[1]
run=Path(__file__).resolve().parent/group
weights=run/'weights'
expected={f'epoch{i}.pt' for i in range(100)}
assert {p.name for p in weights.glob('epoch*.pt') if p.stat().st_size>0}==expected
assert all((weights/name).stat().st_size>0 for name in ('best.pt','last.pt'))
with (run/'results.csv').open() as f:rows=list(csv.DictReader(f))
assert [int(r['epoch']) for r in rows]==list(range(1,101))
for name in ('layout_training.json','layout_best.json'):
    audit=json.loads((run/name).read_text())
    assert audit['actual_sources']==desired_sources(group) and audit['forward_verified']
geom=json.loads((run/'actual_geometry.json').read_text())
assert geom['configured']==GEOMETRY and geom['data_sha256']==SPLIT_SHA and geom['all_other_checked_args_match']
manifest=json.loads((run/'experiment_manifest.json').read_text())
assert all(manifest['training'][k]==v for k,v in GEOMETRY.items())
assert (run/'test_metrics.json').stat().st_size>0
best=max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
record={'group':group,'epochs':100,'epoch_weights':100,'best_val_epoch':int(best['epoch']),
        'best_val_AP':100*float(best['metrics/mAP50-95(B)']),'actual_sources':desired_sources(group),
        'geometry':GEOMETRY,'data_sha256':SPLIT_SHA,'best_and_last_present':True}
(run/'archive_verification.json').write_text(json.dumps(record,indent=2)+'\n')
print('ARCHIVE VERIFIED',json.dumps(record),flush=True)
