"""Combine the original 11 results with three verified corrected runs."""
import csv
import json
from pathlib import Path

BATCH=Path(__file__).resolve().parent
PREV=BATCH.parent/'temporal19_cross6_20261218'
with (PREV/'comparison_11.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
layouts={'temporal_ir':'IR only','temporal_rgb':'RGB only','temporal_feature_up':'same layer','temporal_cross_all':'p2,p3,p4,p5','temporal_input_up':'input upsampling','two':'p2,p3','three':'p3','two_three':'p2,p3','two_three_four':'p2,p3,p4','two_five':'p2,p3,p5','two_four':'p2,p3,p4','two_three_repeat':'p2,p3','two_three_five':'p2,p3,p5','two_three_four_repeat':'p2,p3,p4'}
for row in rows:
    row['actual_layout']=layouts[row['group']]
    row.setdefault('original_group',row['group'])
for name,expected in [('two_fixed',['p2']),('two_five_fixed',['p2','p5']),('two_four_fixed',['p2','p4'])]:
    path=BATCH/'coco_reval'/name/'comparison.json'
    if not path.is_file():
        print('Pending or failed:',name);continue
    audit=json.loads((BATCH/name/'layout_best.json').read_text())
    assert audit['expected_cross_layers']==expected and audit['forward_verified']
    assert [p for p,src in audit['actual_sources'].items() if p!=src]==expected
    data=json.loads(path.read_text());counts=data['counts']
    assert counts['images']==1713 and counts['annotations']==2749 and counts['test_sha256']=='6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e'
    c=data['cocoeval']
    rows.append(dict(group=name,coco_AP50_95=100*c['AP50-95'],coco_AP50=100*c['AP50'],coco_AP75=100*c['AP75'],fire_AP=100*c['per_class']['fire']['AP50-95'],person_AP=100*c['per_class']['person']['AP50-95'],small_AP=100*c['AP_small'],fire_small_AP=100*c['per_class']['fire']['AP_small'],person_small_AP=100*c['per_class']['person']['AP_small'],ultralytics_AP50_95=100*data['ultralytics_same_pass']['metrics/mAP50-95(B)'],actual_layout=','.join(expected),original_group=name))
with (BATCH/'comparison_14.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(f'Combined comparison {len(rows)}/14 results')
