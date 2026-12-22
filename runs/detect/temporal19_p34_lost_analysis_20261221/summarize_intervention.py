"""Summarize full TEST fixed-weight P3/P4 perturbations and equal-FP operating points."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FULL = ROOT/'full'
OUT = ROOT/'summary'
OUT.mkdir(exist_ok=True)
MODES = ('baseline','P3_coarse','P4_coarse','P34_coarse')
KEYS = ['frame','target','class']


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')


verification = json.loads((FULL/'verification.json').read_text())
assert verification['frames']==1713 and verification['targets']==2749 and verification['baseline_hit_exact']
assert max(verification['max_fixed_errors'].values())<1e-6
cohorts = pd.read_csv(ROOT/'existing/paired_cohorts.csv')
raw = pd.read_csv(FULL/'per_target.csv')
raw = raw.merge(cohorts[KEYS+['cohort']],on=KEYS,validate='many_to_one')
assert len(raw)==4*2749
baseline = raw[raw['mode']=='baseline']
fp = pd.read_csv(FULL/'false_candidates.csv')
ap = pd.read_csv(FULL/'coco_size.csv')

result = []
for mode in MODES:
    rows = raw[raw['mode']==mode]
    assert len(rows)==2749 and not rows.duplicated(KEYS).any()
    shared = rows.merge(baseline[KEYS+['hit','score','anchor_score','anchor_iou']],on=KEYS,suffixes=('','_base'),validate='one_to_one')
    scores = ap[(ap['mode']==mode)&(ap.area=='all')].set_index('class').AP*100
    tiny = ap[(ap['mode']==mode)&(ap.area=='tiny')].set_index('class').AP*100
    record = dict(mode=mode,AP=float(scores.mean()),fire_AP=float(scores.fire),person_AP=float(scores.person),tiny_person_AP=float(tiny.person))
    for category in ('fire','person'):
        a = shared[shared['class']==category]
        for code, mask in [('hits',a.hit),('recovered',a.hit & ~a.hit_base),('lost',~a.hit & a.hit_base)]:
            record[category+'_'+code]=int(mask.sum())
        record[category+'_FP']=int(fp[(fp['mode']==mode)&(fp.category==category)].fp.sum())
    for cohort in ('lost','gained','both_hit','both_missed'):
        a = shared[(shared['class']=='person')&(shared.cohort==cohort)]
        record['person_'+cohort+'_hits']=int(a.hit.sum())
        if cohort=='lost':
            record['lost_score_median']=float(a.score.median())
            record['lost_fixed_anchor_score_change']=float((a.anchor_score-a.anchor_score_base).median())
            record['lost_fixed_anchor_iou_change']=float((a.anchor_iou-a.anchor_iou_base).median())
            record['lost_fixed_anchor_recovers']=int(((a.anchor_score>=.25)&(a.anchor_iou>=.5)).sum())
    result.append(record)
save('intervention_summary',result)

def xyxy(box):
    x,y,w,h = box
    return np.array([x,y,x+w,y+h],dtype=float)


truth_data = json.loads((FULL/'ground_truth.json').read_text())
truth = defaultdict(list)
for row in truth_data['annotations']: truth[row['image_id']].append(row)

budget_rows = []
budget = {c:int(fp[(fp['mode']=='baseline')&(fp.category==c)].fp.sum()) for c in ('fire','person')}
for mode in MODES:
    predictions = defaultdict(list)
    for pred in json.loads((FULL/f'{mode}_predictions.json').read_text()): predictions[pred['image_id']].append(pred)
    events = defaultdict(list)
    for image_id,preds in predictions.items():
        gt = truth[image_id]
        boxes = np.array([xyxy(t['bbox']) for t in gt]).reshape(-1,4)
        classes = np.array([t['category_id'] for t in gt])
        used = np.zeros(len(gt),dtype=bool)
        for pred in sorted(preds,key=lambda x:-x['score']):
            cand = np.flatnonzero((classes==pred['category_id'])&~used)
            box = xyxy(pred['bbox']); group = boxes[cand]
            wh = np.maximum(np.minimum(box[2:],group[:,2:])-np.maximum(box[:2],group[:,:2]),0)
            inter = wh[:,0]*wh[:,1]
            iou = inter/(np.prod(box[2:]-box[:2])+np.prod(group[:,2:]-group[:,:2],axis=1)-inter+1e-7)
            hit = bool(len(iou) and iou.max()>=.5)
            idx = int(cand[iou.argmax()]) if hit else -1
            if hit: used[idx]=True
            events[pred['category_id']].append(dict(score=pred['score'],hit=hit,tiny=hit and gt[idx]['area']<256))
    for c,label in ((1,'fire'),(2,'person')):
        ev = pd.DataFrame(events[c])
        ranked = ev.assign(fp=~ev.hit).sort_values('score',ascending=False)
        steps = ranked.groupby('score',sort=False).agg(fp=('fp','sum'),tp=('hit','sum'),tiny=('tiny','sum')).cumsum()
        within = steps[steps.fp<=budget[label]]
        row = within.iloc[-1]
        budget_rows.append(dict(mode=mode,category=label,budget=budget[label],FP=int(row.fp),hits=int(row.tp),tiny_hits=int(row.tiny),threshold=float(within.index[-1])))
save('same_FP',budget_rows)

spatial = pd.read_csv(FULL/'spatial.csv').rename(columns={'category':'class'})
spatial = spatial.merge(cohorts[KEYS+['cohort']],on=KEYS,validate='many_to_one')
spatial_base = spatial[spatial['mode']=='baseline'][KEYS+['layer','contrast','spatial']]
spatial = spatial.merge(spatial_base,on=KEYS+['layer'],suffixes=('','_base'),validate='many_to_one')
spatial['contrast_delta']=spatial.contrast-spatial.contrast_base
spatial['spatial_delta']=spatial.spatial-spatial.spatial_base
spatial = spatial.merge(raw[['mode',*KEYS,'hit','score','anchor_score']],on=['mode',*KEYS],validate='many_to_one')
spatial_rows = []
for (mode,category,cohort,layer), a in spatial.groupby(['mode','class','cohort','layer']):
    for subset,b in [('all',a),('hit',a[a.hit]),('miss',a[~a.hit])]:
        if len(b):
            spatial_rows.append(dict(mode=mode,category=category,cohort=cohort,layer=layer,subset=subset,n=len(b),
                                     contrast_median=b.contrast.median(),contrast_delta=b.contrast_delta.median(),
                                     spatial_delta=b.spatial_delta.median()))
save('cohort_feature_intervention', spatial_rows)

lost = raw[(raw['class']=='person')&(raw.cohort=='lost')]
wide = lost.pivot(index=KEYS,columns='mode',values=['hit','score','anchor_score','anchor_iou'])
wide.columns = ['_'.join(c) for c in wide.columns]
wide = wide.reset_index()
save('lost_intervention_details',wide)
print(pd.DataFrame(result).to_string(index=False))
print(pd.DataFrame(budget_rows).to_string(index=False))
print(pd.DataFrame(spatial_rows).query("category=='person' and cohort=='lost' and layer in ['Neck_P2','HeadCls_P2'] and subset=='all'").to_string(index=False))
