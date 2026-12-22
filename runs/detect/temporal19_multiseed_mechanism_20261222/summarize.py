"""Summarize same-seed comparisons, three-seed repeatability and box/score exchange diagnostics."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BATCH=Path(__file__).resolve().parent;OUT=BATCH/'summary';OUT.mkdir(exist_ok=True)
SEEDS=(0,1,2);MODES=('C','E','P235');CLASSES=('fire','person')
HYBRIDS=('Ebox_P235score','P235box_Escore','Cbox_Escore','Ebox_Cscore');EVAL=(*MODES,*HYBRIDS)
SIZES=('all','tiny','small','small_combined','medium','large')
keys=['frame','target','class','video','size','area','short_edge']
fields=['hit','max_raw_iou','qualified_score','qualified_score75','score_at_max_iou','best_qualified_iou','best_anchor_index','best_raw_stage',
        'C_reference_qualified','E_reference_qualified','C_anchor_score','C_anchor_iou','E_anchor_score','E_anchor_iou']


def save(name,rows):pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
def read(seed,name,ext='csv'):
    path=BATCH/f'seed{seed}'/f'{name}.{ext}';return json.loads(path.read_text()) if ext=='json' else pd.read_csv(path)
def subset(df,size):return df if size=='all' else df[df.area<1024] if size=='small_combined' else df[df['size']==size]
def med(a):return float(a.median()) if len(a) else np.nan


manifests={s:read(s,'manifest','json') for s in SEEDS}
assert all(m['regions']==manifests[0]['regions'] for m in manifests.values()) and all(m['grid_shapes']==manifests[0]['grid_shapes'] for m in manifests.values())
assert all(m['regions']['test']['n']==6242 for m in manifests.values())
(OUT/'verification.json').write_text(json.dumps(manifests,indent=2))
ap=[];raw=[];paired=[];all_targets=[];stability=[];probe=[];spatial=[];budgets=[]
for seed in SEEDS:
    tables={m:read(seed,m+'_targets') for m in MODES}
    joined=tables['C'][keys].copy()
    for m,table in tables.items():
        assert len(table)==2749 and table[keys].equals(joined[keys])
        for f in fields:joined[m+'_'+f]=table[f]
    joined['seed']=seed;all_targets.append(joined)
    for m in MODES:
        d=tables[m]
        for label in CLASSES:
            x=d[d['class']==label]
            for size in SIZES:
                a=subset(x,size);q=a.max_raw_iou>=.5
                raw.append({'seed':seed,'mode':m,'class':label,'size':size,'n':len(a),'hits':int(a.hit.sum()),'has_qualified':int(q.sum()),
                            'has_qualified75':int((a.max_raw_iou>=.75).sum()),'low_score_miss':int((~a.hit&q&(a.qualified_score<.25)).sum()),
                            'localization_miss':int((~a.hit&~q).sum()),'post_miss':int((~a.hit&q&(a.qualified_score>=.25)).sum()),
                            'median_score':med(a.qualified_score),'median_iou':med(a.max_raw_iou),'median_score75':med(a.qualified_score75),
                            'median_best_score_iou':med(a.best_qualified_iou)})
    for before,after in [('C','E'),('E','P235'),('C','P235')]:
        ref='E' if before=='E' else 'C'
        for label in CLASSES:
            a=joined[joined['class']==label]
            for size in SIZES:
                b=subset(a,size)
                for video,x in [('all',b),*b.groupby('video')]:
                    q=(x[before+'_max_raw_iou']>=.5)&(x[after+'_max_raw_iou']>=.5)
                    score=x[after+'_qualified_score']-x[before+'_qualified_score'];iou=x[after+'_max_raw_iou']-x[before+'_max_raw_iou']
                    anchorq=x[before+'_'+ref+'_reference_qualified'];anchor_score=x[after+'_'+ref+'_anchor_score']-x[before+'_'+ref+'_anchor_score'];anchor_iou=x[after+'_'+ref+'_anchor_iou']-x[before+'_'+ref+'_anchor_iou']
                    gained=~x[before+'_hit']&x[after+'_hit'];lost=x[before+'_hit']&~x[after+'_hit'];g=x[gained&q];l=x[lost&q]
                    paired.append({'seed':seed,'before':before,'after':after,'class':label,'size':size,'video':video,'n':len(x),'both_qualified':int(q.sum()),
                                   'gained':int(gained.sum()),'lost':int(lost.sum()),'net':int(gained.sum()-lost.sum()),'median_score_delta_all':med(score),
                                   'median_score_delta_both_qualified':med(score[q]),'score_improved_both_qualified':int((score[q]>0).sum()),
                                   'median_iou_delta':med(iou),'median_qualified_score75_delta':med(x[after+'_qualified_score75']-x[before+'_qualified_score75']),
                                   'reference_anchor_qualified':int(anchorq.sum()),'median_fixed_anchor_score_delta':med(anchor_score[anchorq]),
                                   'median_fixed_anchor_iou_delta':med(anchor_iou[anchorq]),'fixed_anchor_score_improved':int((anchor_score[anchorq]>0).sum()),
                                   'gained_both_qualified':len(g),'gained_score_before':med(g[before+'_qualified_score']),'gained_score_after':med(g[after+'_qualified_score']),
                                   'lost_both_qualified':len(l),'lost_score_before':med(l[before+'_qualified_score']),'lost_score_after':med(l[after+'_qualified_score'])})
    for m in EVAL:ap.extend(read(seed,m+'_coco_size').assign(seed=seed,mode=m).to_dict('records'))
    probe.extend(read(seed,'probe').assign(seed=seed).to_dict('records'))
    for m in MODES:
        df=read(seed,m+'_spatial')
        for label in (*CLASSES,'unannotated_background'):
            x=df[df['class']==label]
            for size in ('all','tiny','small_combined'):
                a=x if size=='all' else x[x.area<256] if size=='tiny' else x[x.area<1024]
                for layer,g in a.groupby('layer'):
                    spatial.append({'seed':seed,'mode':m,'class':label,'size':size,'layer':layer,'n':len(g),'median_relative_rms':med(g.relative_rms),
                                    'median_spatial_variation':med(g.relative_spatial_variation),'median_local_contrast':med(g.local_contrast)})
    gt=read(seed,'ground_truth','json');gtb=defaultdict(list)
    for a in gt['annotations']:gtb[a['image_id']].append(a)
    def xyxy(b):x,y,w,h=b;return np.array([x,y,x+w,y+h],dtype=float)
    def iou(box,boxes):
        if not len(boxes):return np.zeros(0)
        wh=np.maximum(np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2]),0);inter=wh[:,0]*wh[:,1]
        return inter/(np.prod(box[2:]-box[:2])+np.prod(boxes[:,2:]-boxes[:,:2],axis=1)-inter+1e-7)
    baseline_budget={}
    for m in EVAL:
        pb=defaultdict(list);events=defaultdict(list)
        for a in read(seed,m+'_pred','json'):pb[a['image_id']].append(a)
        for imgid,ps in pb.items():
            t=gtb[imgid];boxes=np.array([xyxy(a['bbox']) for a in t]).reshape(-1,4);cls=np.array([a['category_id'] for a in t]);matched=np.zeros(len(t),bool)
            for a in sorted(ps,key=lambda v:-v['score']):
                ids=np.flatnonzero((cls==a['category_id'])&~matched);ious=iou(xyxy(a['bbox']),boxes[ids]);k=-1
                if len(ious) and ious.max()>=.5:k=int(ids[ious.argmax()]);matched[k]=True
                area=t[k]['area'] if k>=0 else -1
                events[a['category_id']].append({'score':a['score'],'tp':k>=0,'tiny':0<=area<256,'small_combined':0<=area<1024})
        for cat,label in enumerate(CLASSES,1):
            e=pd.DataFrame(events[cat]).sort_values('score',ascending=False);fixed=e[e.score>=.25];fp=int((~fixed.tp).sum())
            if m=='C':baseline_budget[label]=fp
            steps=e.assign(false=~e.tp).groupby('score',sort=False).agg(fp=('false','sum'),tp=('tp','sum'),tiny=('tiny','sum'),small=('small_combined','sum')).cumsum()
            ok=steps[steps.fp<=baseline_budget[label]];row=ok.iloc[-1]
            budgets.append({'seed':seed,'mode':m,'class':label,'budget':baseline_budget[label],'actual_fp':int(row.fp),'hits':int(row.tp),'tiny_hits':int(row.tiny),
                            'small_combined_hits':int(row.small),'threshold':float(ok.index[-1]),'fixed_hits':int(fixed.tp.sum()),'fixed_fp':fp})

targets=pd.concat(all_targets,ignore_index=True);save('paired_targets',targets)
for m in MODES:
    for label in CLASSES:
        d=targets[targets['class']==label]
        for size in SIZES:
            a=subset(d,size);g=a.groupby(['frame','target','class'])
            score_std=g[m+'_qualified_score'].std();iou_std=g[m+'_max_raw_iou'].std();hit_n=g[m+'_hit'].sum()
            stability.append({'mode':m,'class':label,'size':size,'n':len(hit_n),'median_target_score_std':med(score_std),'median_target_iou_std':med(iou_std),
                              'hit_all_3':int((hit_n==3).sum()),'hit_none':int((hit_n==0).sum()),'hit_varied':int(((hit_n>0)&(hit_n<3)).sum())})
direction=[]
for label in CLASSES:
    d=targets[targets['class']==label]
    for size in SIZES:
        a=subset(d,size).copy()
        for metric in ('qualified_score','max_raw_iou','qualified_score75','E_anchor_score','E_anchor_iou','hit'):
            a['improved']=a['P235_'+metric].astype(float)>a['E_'+metric].astype(float)
            count=a.groupby(['frame','target','class']).improved.sum()
            direction.append({'class':label,'size':size,'metric':metric,'n':len(count),**{f'improve_{n}_seeds':int((count==n).sum()) for n in range(4)}})
for f,r in [('raw_summary',raw),('paired_changes',paired),('target_stability',stability),('repeat_direction_P235_vs_E',direction),('coco_size',ap),('probe',probe),('spatial_summary',spatial),('equal_fp',budgets)]:save(f,r)

df=pd.DataFrame(ap);df[['AP','AP50','AP75']]*=100
overall=df[(df.area=='all')].groupby(['seed','mode'],as_index=False)[['AP','AP50','AP75']].mean().assign(area='all',**{'class':'overall'})
performance=pd.concat([df,overall],ignore_index=True);save('ap_percent',performance)
agg=performance.groupby(['mode','class','area'])[['AP','AP50','AP75']].agg(['mean','std']).reset_index();agg.columns=['_'.join(filter(None,c)) for c in agg.columns];save('ap_seed_summary',agg)
pr=pd.DataFrame(probe)
prsum=pr.groupby(['mode','layer','task','size'])[['test_ba','positive_recall','negative_recall']].agg(['mean','std']).reset_index();prsum.columns=['_'.join(filter(None,c)) for c in prsum.columns];save('probe_seed_summary',prsum)
sp=pd.DataFrame(spatial);spsum=sp.groupby(['mode','class','size','layer'])[['median_relative_rms','median_spatial_variation','median_local_contrast']].agg(['mean','std']).reset_index();spsum.columns=['_'.join(filter(None,c)) for c in spsum.columns];save('spatial_seed_summary',spsum)

fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
for ax,metric,area,label,order in [(axes[0],'AP','tiny','person',['E','Ebox_P235score','P235box_Escore','P235']),(axes[1],'AP','all','overall',['C','Cbox_Escore','Ebox_Cscore','E'])]:
    a=performance[(performance.area==area)&(performance['class']==label)].pivot(index='mode',columns='seed',values=metric).reindex(order)
    a.plot.bar(ax=ax,color=['#557ca3','#d38a44','#508b72'],rot=20)
    ax.set_title('Tiny-person AP: box/score exchange' if label=='person' else 'Overall AP: box/score exchange');ax.set_ylabel('AP50-95 (%)');ax.set_xlabel('')
fig.savefig(OUT/'box_score_exchange.png',dpi=180);plt.close(fig)

lay=['AlignedIR_P2','AlignedIR_P3','AlignedIR_P5','Fused_P2','Fused_P3','Fused_P5','Neck_P2','HeadCls_P2']
fig,axes=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
for ax,task in zip(axes,('person_background','fire_background')):
    a=prsum[(prsum.task==task)&(prsum['size']=='tiny')&prsum.layer.isin(lay)].pivot(index='layer',columns='mode',values='test_ba_mean').reindex(lay)[list(MODES)]*100
    v=a.to_numpy();im=ax.imshow(v,cmap='YlGnBu',vmin=50,vmax=100,aspect='auto')
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):ax.text(j,i,f'{v[i,j]:.1f}',ha='center',va='center',color='white' if v[i,j]>82 else 'black',fontsize=8)
    ax.set_xticks(range(3),MODES);ax.set_yticks(range(len(lay)),lay);ax.set_title('Tiny '+task.replace('_',' vs '))
fig.colorbar(im,ax=axes.ravel().tolist(),label='Three-seed mean balanced accuracy (%)');fig.savefig(OUT/'tiny_readability.png',dpi=180);plt.close(fig)
print('COMPLETE',OUT)
