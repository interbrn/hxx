"""Append the completed P4 / P3+P4 controls to the archived comparison table."""
import csv
import json
from pathlib import Path

BATCH=Path(__file__).resolve().parent
OWN=json.loads((BATCH/'preflight.json').read_text())['name']
with (BATCH.parent/'temporal19_cross3_fixed_20261219/comparison_14.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==14
for dirname,name,expected in [
    ('temporal19_cross_p34_20261220','three_four',{'p2':'p2','p3':'p2','p4':'p3','p5':'p5'}),
    ('temporal19_cross_p4_20261220','four',{'p2':'p2','p3':'p3','p4':'p3','p5':'p5'}),
]:
    folder=BATCH.parent/dirname
    comparison=folder/'coco_reval'/name/'comparison.json'
    archive=folder/name/'archive_verification.json'
    if not comparison.is_file() or not archive.is_file():
        assert name!=OWN, f'Own evaluation incomplete: {name}'
        continue
    try:
        result=json.loads(comparison.read_text())
    except json.JSONDecodeError:
        if name==OWN:
            raise
        continue
    audit=json.loads((folder/name/'layout_best.json').read_text())
    assert audit['actual_sources']==expected and audit['forward_verified']
    assert json.loads(archive.read_text())['epoch_weights']==100
    counts=result['counts']
    assert counts['images']==1713 and counts['annotations']==2749 and counts['test_sha256']=='6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e'
    c=result['cocoeval']
    row={'group':name,'coco_AP50_95':100*c['AP50-95'],'coco_AP50':100*c['AP50'],'coco_AP75':100*c['AP75'],
         'fire_AP':100*c['per_class']['fire']['AP50-95'],'person_AP':100*c['per_class']['person']['AP50-95'],
         'small_AP':100*c['AP_small'],'fire_small_AP':100*c['per_class']['fire']['AP_small'],
         'person_small_AP':100*c['per_class']['person']['AP_small'],
         'ultralytics_AP50_95':100*result['ultralytics_same_pass']['metrics/mAP50-95(B)'],
         'actual_layout':','.join(p for p,src in expected.items() if p!=src),'original_group':name}
    assert name not in {r['group'] for r in rows}
    rows.append(row)
    print(json.dumps(row,indent=2),flush=True)
with (BATCH/f'comparison_{len(rows)}.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
