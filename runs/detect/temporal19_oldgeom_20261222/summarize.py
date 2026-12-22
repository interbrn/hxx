"""Four-cell temporal19 augmentation-by-source comparison using the same COCO protocol."""
import csv
import json
from pathlib import Path
from spec import MODELS,SPLIT_SHA,GEOMETRY

BATCH=Path(__file__).resolve().parent
rows=[]
for group,spec in MODELS.items():
    family='C' if group=='C_oldgeom' else 'P2'
    for aug,run,comparison in [('new',spec['folder']/spec['parent'],spec['folder']/'coco_reval'/spec['parent']/'comparison.json'),
                               ('oldgeom',BATCH/group,BATCH/'coco_reval'/group/'comparison.json')]:
        if not comparison.is_file():continue
        d=json.loads(comparison.read_text())
        assert d['counts']['images']==1713 and d['counts']['annotations']==2749 and d['counts']['test_sha256']==SPLIT_SHA['test']
        if aug=='oldgeom':
            archive=json.loads((run/'archive_verification.json').read_text());assert archive['epochs']==100 and archive['geometry']==GEOMETRY
        with (run/'results.csv').open() as f:train=list(csv.DictReader(f))
        assert len(train)==100
        best=max(train,key=lambda x:float(x['metrics/mAP50-95(B)']))
        c=d['cocoeval'];classes=c['per_class']
        rows.append(dict(family=family,augmentation=aug,name=run.name,best_epoch=int(best['epoch']),best_val_AP=100*float(best['metrics/mAP50-95(B)']),
                         overall_AP=100*c['AP50-95'],AP75=100*c['AP75'],fire_AP=100*classes['fire']['AP50-95'],person_AP=100*classes['person']['AP50-95'],
                         fire_small_AP=100*classes['fire']['AP_small'],person_small_AP=100*classes['person']['AP_small'],
                         ultralytics_AP=100*d['ultralytics_same_pass']['metrics/mAP50-95(B)']))

def save(path,data):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)

assert len(rows)==4,('incomplete comparison',rows)
save(BATCH/'comparison_4.csv',rows)
lookup={(r['family'],r['augmentation']):r for r in rows}
effects=[]
for metric in ('overall_AP','fire_AP','person_AP','AP75','fire_small_AP','person_small_AP','best_val_AP'):
    c0,p0,c1,p1=(lookup[k][metric] for k in (('C','new'),('P2','new'),('C','oldgeom'),('P2','oldgeom')))
    effects.append(dict(metric=metric,C_new=c0,P2_new=p0,C_oldgeom=c1,P2_oldgeom=p1,
        P2_gain_new=p0-c0,P2_gain_oldgeom=p1-c1,change_in_P2_gain=(p1-c1)-(p0-c0)))
save(BATCH/'augmentation_source_interaction.csv',effects)
print('FOUR-CELL COMPARISON COMPLETE',json.dumps(effects,indent=2),flush=True)


# Refresh unified Ultralytics metrics after both geometry controls finish.
import subprocess
import sys
subprocess.run([sys.executable, str(BATCH.parent / 'temporal19_ultralytics_unified_20261222/run.py'), '--only', BATCH.name], check=True)
