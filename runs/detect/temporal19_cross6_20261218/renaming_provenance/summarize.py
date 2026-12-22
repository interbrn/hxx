"""Collect matching COCOeval results from the new six and prior five runs."""
import csv
import json
from pathlib import Path

BATCH = Path(__file__).resolve().parent
OLD = BATCH.parent/'temporal19_20261215_223002_WyTgo4x7'
old_names = ['temporal_ir','temporal_rgb','temporal_feature_up','temporal_cross_all','temporal_input_up']
new_names = ['two','three','two_three','two_three_four','two_five','two_four']
rows = []
for base, names in [(OLD, old_names), (BATCH, new_names)]:
    for name in names:
        path = base/'coco_reval'/name/'comparison.json'
        if not path.is_file():
            print('Pending or failed:', name)
            continue
        data = json.loads(path.read_text())
        counts = data['counts']
        assert counts['images'] == 1713 and counts['annotations'] == 2749
        assert counts['test_sha256'] == '6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e'
        coco = data['cocoeval']
        rows.append({'group': name, 'coco_AP50_95': 100*coco['AP50-95'], 'coco_AP50': 100*coco['AP50'],
                     'coco_AP75': 100*coco['AP75'], 'fire_AP': 100*coco['per_class']['fire']['AP50-95'],
                     'person_AP': 100*coco['per_class']['person']['AP50-95'],
                     'small_AP': 100*coco['AP_small'], 'fire_small_AP': 100*coco['per_class']['fire']['AP_small'],
                     'person_small_AP': 100*coco['per_class']['person']['AP_small'],
                     'ultralytics_AP50_95': 100*data['ultralytics_same_pass']['metrics/mAP50-95(B)']})
if rows:
    with (BATCH/'comparison_11.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
print(f'Comparison contains {len(rows)}/11 results')
