"""Evaluate three seeds per actual layout with COCO and class-specific equal false-candidate budgets."""
import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from spec import ROOT,MODELS,SPLIT_SHA
sys.path.insert(0,str(ROOT))
from tools.ratio2_ab_small_fire import coco_tools
COCO,COCOeval=coco_tools()

BATCH=Path(__file__).resolve().parent
OUT=BATCH/'summary';OUT.mkdir(exist_ok=True)
classes=('fire','person')


def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')


def bbox_xyxy(b):
    x,y,w,h=b;return np.array([x,y,x+w,y+h],dtype=float)


def overlaps(box,boxes):
    if not len(boxes):return np.zeros(0)
    wh=np.maximum(np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2]),0)
    inter=wh[:,0]*wh[:,1];area=np.prod(box[2:]-box[:2]);areas=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    return inter/(area+areas-inter+1e-7)


def eval_extra(gt,pred):
    # The same COCOeval, adding an area<16^2 diagnostic bin.
    with contextlib.redirect_stdout(io.StringIO()):
        g=COCO(); g.dataset=gt;g.createIndex();d=g.loadRes(pred);ev=COCOeval(g,d,'bbox')
        ev.params.areaRng=[[0,1e10],[0,256],[256,1024],[1024,9216],[9216,1e10]]
        ev.params.areaRngLbl=['all','tiny','small','medium','large'];ev.evaluate();ev.accumulate()
    values={}
    for c,label in enumerate(classes):
        for area in ('tiny','small','medium','large'):
            p=ev.eval['precision'][:,:,c,ev.params.areaRngLbl.index(area),-1];valid=p[p>=0]
            values[f'{label}_{area}_AP']=100*float(valid.mean()) if len(valid) else np.nan
    return values


def match_events(gt,pred):
    gtb=defaultdict(list);pb=defaultdict(list);events=defaultdict(list)
    for a in gt['annotations']:gtb[a['image_id']].append(a)
    for a in pred:pb[a['image_id']].append(a)
    for imgid,preds in pb.items():
        truth=gtb[imgid];boxes=np.array([bbox_xyxy(t['bbox']) for t in truth]).reshape(-1,4)
        cls=np.array([t['category_id'] for t in truth]);matched=np.zeros(len(truth),dtype=bool)
        for a in sorted(preds,key=lambda x:-x['score']):
            ids=np.flatnonzero((cls==a['category_id'])&~matched);iou=overlaps(bbox_xyxy(a['bbox']),boxes[ids]);idx=-1
            if len(iou) and iou.max()>=.5:
                idx=int(ids[iou.argmax()]);matched[idx]=True
            area=truth[idx]['area'] if idx>=0 else -1
            events[a['category_id']].append({'score':a['score'],'tp':idx>=0,'tiny':0<=area<256,'small_combined':0<=area<1024})
    return {c:pd.DataFrame(v).sort_values('score',ascending=False) for c,v in events.items()}


rows=[]; events_by_run={}; incomplete=[]
for seed in (0,1,2):
    for family,spec in MODELS.items():
        name=spec['parent'] if seed==0 else f'{family}_s{seed}'
        folder=spec['folder'] if seed==0 else BATCH
        reval=folder/'coco_reval'/name;run=folder/name
        if not (reval/'comparison.json').exists():incomplete.append(f'{family}_s{seed}');continue
        r=json.loads((reval/'comparison.json').read_text());counts=r['counts']
        assert counts['test_sha256']==SPLIT_SHA['test'] and counts['images']==1713 and counts['annotations']==2749
        log=pd.read_csv(run/'results.csv');assert len(log)==100
        assert len(list((run/'weights').glob('epoch*.pt')))==100
        if seed>0:assert json.loads((run/'archive_verification.json').read_text())['seed']==seed
        best=log.loc[log['metrics/mAP50-95(B)'].idxmax()];c=r['cocoeval']
        row={'family':family,'seed':seed,'group':name,'best_val_epoch':int(best.epoch),'best_val_AP':100*float(best['metrics/mAP50-95(B)']),
             'overall_AP':100*c['AP50-95'],'AP50':100*c['AP50'],'AP75':100*c['AP75'],'fire_AP':100*c['per_class']['fire']['AP50-95'],
             'person_AP':100*c['per_class']['person']['AP50-95'],'fire_AP_small_COCO':100*c['per_class']['fire']['AP_small'],
             'person_AP_small_COCO':100*c['per_class']['person']['AP_small'],'ultralytics_AP':100*r['ultralytics_same_pass']['metrics/mAP50-95(B)']}
        gt=json.loads((reval/'ground_truth.json').read_text());pred=json.loads((reval/'predictions.json').read_text())
        row.update(eval_extra(gt,pred));events_by_run[family,seed]=match_events(gt,pred)
        rows.append(row);print('summarized',family,seed,flush=True)
budgets=[]
for row in rows:
    family,seed=row['family'],row['seed']
    for cat,label in enumerate(classes,1):
        e=events_by_run[family,seed][cat];fixed=e[e.score>=.25]
        row[f'{label}_fixed_hits']=int(fixed.tp.sum());row[f'{label}_fixed_fp']=int((~fixed.tp).sum())
        if ('C',seed) not in events_by_run:continue
        base=events_by_run['C',seed][cat];fixed_c=base[base.score>=.25];budget=int((~fixed_c.tp).sum())
        steps=e.assign(false=~e.tp).groupby('score',sort=False).agg(fp=('false','sum'),tp=('tp','sum'),tiny=('tiny','sum'),small=('small_combined','sum')).cumsum()
        feasible=steps[steps.fp<=budget]
        if len(feasible):
            b=feasible.iloc[-1];fp,hits,tiny,small=int(b.fp),int(b.tp),int(b.tiny),int(b.small);threshold=float(feasible.index[-1])
        else:fp=hits=tiny=small=0;threshold=1.
        for metric,v in [('equal_fp_hits',hits),('equal_fp_tiny_hits',tiny),('equal_fp_small_combined_hits',small)]:row[f'{label}_{metric}']=v
        budgets.append({'family':family,'seed':seed,'class':label,'C_seed_budget':budget,'actual_fp':fp,'hits':hits,'tiny_hits':tiny,'small_combined_hits':small,'threshold':threshold})
save('seed_results',rows);save('equal_fp_budget',budgets)
df=pd.DataFrame(rows)
metrics=['overall_AP','fire_AP','person_AP','AP75','fire_tiny_AP','person_tiny_AP','fire_AP_small_COCO','person_AP_small_COCO',
         'fire_equal_fp_hits','person_equal_fp_hits','fire_equal_fp_tiny_hits','person_equal_fp_tiny_hits','person_equal_fp_small_combined_hits']
summary=[];paired=[]
for family,part in df.groupby('family'):
    for metric in metrics:
        if metric not in part:continue
        values=part[metric].dropna();summary.append({'family':family,'metric':metric,'n_seeds':len(values),'mean':values.mean(),'std_sample':values.std(ddof=1),
                     **{f'seed{seed}':part.loc[part.seed==seed,metric].iloc[0] if (part.seed==seed).any() else np.nan for seed in (0,1,2)}})
for family in ('E','two_three_five','four'):
    a=df[df.family==family];b=df[df.family=='C'];p=a.merge(b,on='seed',suffixes=('_model','_C'))
    for metric in metrics:
        if metric+'_model' not in p or metric+'_C' not in p:continue
        vals=p[metric+'_model']-p[metric+'_C'];valid=vals.dropna()
        paired.append({'family':family,'metric':metric,'n_paired':len(valid),'mean_delta':valid.mean(),'std_delta':valid.std(ddof=1),
                       **{f'delta_seed{seed}':vals[p.seed==seed].iloc[0] if (p.seed==seed).any() else np.nan for seed in (0,1,2)}})
save('multi_seed_summary',summary);save('paired_deltas_vs_C',paired)
(OUT/'incomplete.json').write_text(json.dumps(incomplete,indent=2))
print('SUMMARY',len(rows),'of 12 seed results; incomplete:',incomplete,flush=True)
