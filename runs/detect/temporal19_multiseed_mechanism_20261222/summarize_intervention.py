"""Aggregate individually coarsened P235 source grids, preserving the seed and target pairing."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BATCH=Path(__file__).resolve().parent;OUT=BATCH/'intervention_summary';OUT.mkdir(exist_ok=True)
conditions=('baseline','P2_coarse','P3_coarse','P5_coarse');classes=('fire','person');sizes=('all','tiny','small','small_combined','medium','large')
def save(name,rows):pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
def sub(a,size):return a if size=='all' else a[a.area<1024] if size=='small_combined' else a[a['size']==size]
def med(a):return float(a.median()) if len(a) else np.nan
def xyxy(b):x,y,w,h=b;return np.array([x,y,x+w,y+h],dtype=float)
def iou(box,boxes):
    if not len(boxes):return np.zeros(0)
    wh=np.maximum(np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2]),0);inter=wh[:,0]*wh[:,1]
    return inter/(np.prod(box[2:]-box[:2])+np.prod(boxes[:,2:]-boxes[:,:2],axis=1)-inter+1e-7)

ap=[];raw=[];prop=[];budget_rows=[];audits={};budget_ref=pd.read_csv(BATCH/'summary/equal_fp.csv')
for seed in (0,1,2):
    folder=BATCH/f'intervention_seed{seed}';audit=json.loads((folder/'manifest.json').read_text());audits[seed]=audit
    assert audit['frames']==1713 and audit['targets']==2749 and audit['baseline_replay']['hit_mismatches']==0
    assert max(audit['unchanged_branch_max_error'].values())<1e-5
    baseline=pd.read_csv(folder/'baseline_targets.csv');gt=json.loads((folder/'ground_truth.json').read_text());gtb=defaultdict(list)
    for a in gt['annotations']:gtb[a['image_id']].append(a)
    prop.extend(pd.read_csv(folder/'propagation.csv').assign(seed=seed).to_dict('records'))
    for condition in conditions:
        co=pd.read_csv(folder/f'{condition}_coco_size.csv').assign(seed=seed,condition=condition);ap.extend(co.to_dict('records'))
        target=pd.read_csv(folder/f'{condition}_targets.csv');pair=baseline.merge(target,on=['frame','target','class','video','area','size'],validate='one_to_one',suffixes=('_base','_now'))
        assert len(pair)==2749
        for label in classes:
            a=pair[pair['class']==label]
            for size in sizes:
                x=sub(a,size);gain=~x.hit_base&x.hit_now;lost=x.hit_base&~x.hit_now;qualified=(x.max_raw_iou_base>=.5)&(x.max_raw_iou_now>=.5)
                raw.append({'seed':seed,'condition':condition,'class':label,'size':size,'n':len(x),'hits':int(x.hit_now.sum()),'gained':int(gain.sum()),'lost':int(lost.sum()),
                            'qualified75':int((x.max_raw_iou_now>=.75).sum()),'qualified75_delta':int((x.max_raw_iou_now>=.75).sum()-(x.max_raw_iou_base>=.75).sum()),
                            'median_max_iou_delta':med(x.max_raw_iou_now-x.max_raw_iou_base),'median_qualified_score_delta':med((x.qualified_score_now-x.qualified_score_base)[qualified]),
                            'median_fixed_anchor_score_delta':med(x.fixed_anchor_score_now-x.fixed_anchor_score_base),'median_fixed_anchor_iou_delta':med(x.fixed_anchor_iou_now-x.fixed_anchor_iou_base)})
        pb=defaultdict(list);events=defaultdict(list)
        for a in json.loads((folder/f'{condition}_pred.json').read_text()):pb[a['image_id']].append(a)
        for imgid,ps in pb.items():
            t=gtb[imgid];boxes=np.array([xyxy(a['bbox']) for a in t]).reshape(-1,4);cls=np.array([a['category_id'] for a in t]);matched=np.zeros(len(t),bool)
            for a in sorted(ps,key=lambda v:-v['score']):
                ids=np.flatnonzero((cls==a['category_id'])&~matched);ious=iou(xyxy(a['bbox']),boxes[ids]);k=-1
                if len(ious) and ious.max()>=.5:k=int(ids[ious.argmax()]);matched[k]=True
                area=t[k]['area'] if k>=0 else -1;events[a['category_id']].append({'score':a['score'],'tp':k>=0,'tiny':0<=area<256})
        for c,label in enumerate(classes,1):
            e=pd.DataFrame(events[c]).sort_values('score',ascending=False);budget=int(budget_ref[(budget_ref.seed==seed)&(budget_ref['mode']=='C')&(budget_ref['class']==label)].budget.iloc[0]);steps=e.assign(false=~e.tp).groupby('score',sort=False).agg(fp=('false','sum'),tp=('tp','sum'),tiny=('tiny','sum')).cumsum();ok=steps[steps.fp<=budget];row=ok.iloc[-1]
            budget_rows.append({'seed':seed,'condition':condition,'class':label,'budget':budget,'fp':int(row.fp),'hits':int(row.tp),'tiny_hits':int(row.tiny),'threshold':float(ok.index[-1])})
for n,rows in [('coco_size',ap),('raw_changes',raw),('propagation',prop),('equal_fp',budget_rows)]:save(n,rows)
(OUT/'verification.json').write_text(json.dumps(audits,indent=2))
df=pd.DataFrame(ap);df[['AP','AP50','AP75']]*=100
overall=df[df.area=='all'].groupby(['seed','condition'],as_index=False)[['AP','AP50','AP75']].mean().assign(area='all',**{'class':'overall'})
df=pd.concat([df,overall],ignore_index=True);save('ap_percent',df)
base=df[df.condition=='baseline'][['seed','class','area','AP','AP50','AP75']]
delta=df.merge(base,on=['seed','class','area'],suffixes=('','_base'),validate='many_to_one')
for key in ('AP','AP50','AP75'):delta[key+'_delta']=delta[key]-delta[key+'_base']
save('ap_changes',delta)
fig,ax=plt.subplots(figsize=(8,4.2),constrained_layout=True)
a=df[(df['class']=='person')&(df.area=='tiny')].pivot(index='condition',columns='seed',values='AP').reindex(conditions);a.plot.bar(ax=ax,color=['#557ca3','#d38a44','#508b72'],rot=0);ax.set_title('P235: tiny-person AP after source coarsening');ax.set_ylabel('COCO AP50–95 (%)');ax.set_xlabel('');fig.savefig(OUT/'tiny_person_source_intervention.png',dpi=180);plt.close(fig)
print('COMPLETE',OUT)
