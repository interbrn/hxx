"""Paired four-layout comparison of C, P3, P4 and P3+P4 on the temporal19 TEST."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path('/home/huangxinxin/undergraduate-github/runs/detect')
BATCH=Path(__file__).resolve().parent
OUT=BATCH/'summary'; OUT.mkdir(exist_ok=True)
modes=('C','three','four','three_four')
names={'C':'C (same)','three':'P3','four':'P4','three_four':'P3+P4'}
dirs={'C':ROOT/'temporal_cde_diagnostics_20261218/full1','three':ROOT/'temporal_cross6_diagnostics_20261219/full1','four':BATCH/'four','three_four':BATCH/'three_four'}
official_dirs={'C':ROOT/'temporal19_20261215_223002_WyTgo4x7/coco_reval/temporal_feature_up','three':ROOT/'temporal19_cross6_20261218/coco_reval/three','four':ROOT/'temporal19_cross_p4_20261220/coco_reval/four','three_four':ROOT/'temporal19_cross_p34_20261220/coco_reval/three_four'}
keys=['frame','target','class','video','size']
classes=('fire','person')
size_names=('all','tiny','small','small_combined','medium','large')


def read(mode,name,ext='csv'):
    path=dirs[mode]/f'{mode}_{name}.{ext}'
    return json.loads(path.read_text()) if ext=='json' else pd.read_csv(path)


def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')


def subset(df,size):
    return df if size=='all' else df[df.area<1024] if size=='small_combined' else df[df['size']==size]


regions={m:read(m,'regions','json') for m in modes}
assert all(regions[m]==regions['C'] for m in modes)
assert regions['C']['test']['n']==6242
det={m:read(m,'detections') for m in modes}
pair=det['C'][keys+['area','short_edge']].copy()
for mode in modes:
    assert len(det[mode])==2749 and det[mode][keys].equals(pair[keys])
    assert np.allclose(det[mode].area,pair.area)
    for col in ('hit','max_raw_iou','qualified_score','best_raw_stage'):
        pair[mode+'_'+col]=det[mode][col]
save('paired_targets',pair)

focus_prior=pd.read_csv(ROOT/'temporal19_p2_restoration_20261220/summary_complement/focus_13.csv')
focus=pair.merge(focus_prior[['frame','target','class']],on=['frame','target','class'],validate='one_to_one')
assert len(focus)==13
save('historical_focus_13_on_new_models',focus)
focus_rows=[]
for mode in modes:
    m=focus[mode+'_max_raw_iou']>=.5
    focus_rows.append({'mode':mode,'n':len(focus),'hits':int(focus[mode+'_hit'].sum()),'qualified':int(m.sum()),
                       'median_score':float(focus[mode+'_qualified_score'].median()),'median_iou':float(focus[mode+'_max_raw_iou'].median())})
save('historical_focus_13_summary',focus_rows)

official=[]; det_summary=[]; fp_summary=[]; sizes=[]; trans=[]
for mode in modes:
    a=json.loads((official_dirs[mode]/'comparison.json').read_text())
    assert a['counts']['test_sha256']=='6a24d42cf28d13adcac70965a978ee7ffb2a3928659beb12da976f463a31cf5e'
    assert a['counts']['images']==1713 and a['counts']['annotations']==2749
    c=a['cocoeval']
    official.append({'mode':mode,'overall_AP':100*c['AP50-95'],'AP75':100*c['AP75'],'fire_AP':100*c['per_class']['fire']['AP50-95'],
                     'person_AP':100*c['per_class']['person']['AP50-95'],'fire_small_AP':100*c['per_class']['fire']['AP_small'],
                     'person_small_AP':100*c['per_class']['person']['AP_small'],'ultralytics_AP':100*a['ultralytics_same_pass']['metrics/mAP50-95(B)']})
    fps=read(mode,'fp').groupby('class').fp.sum()
    fp_summary.extend({'mode':mode,'class':c,'false_candidates':int(fps[c])} for c in classes)
    sizes.extend(read(mode,'coco_size').assign(mode=mode).to_dict('records'))
    for c in classes:
        a=det[mode][det[mode]['class']==c]
        for size in size_names:
            b=subset(a,size); q=b.max_raw_iou>=.5; miss=~b.hit
            det_summary.append({'mode':mode,'class':c,'size':size,'n':len(b),'hits':int(b.hit.sum()),'low_score_miss':int((miss&q&(b.qualified_score<.25)).sum()),
                                'localization_miss':int((miss&~q).sum()),'post_miss':int((miss&q&(b.qualified_score>=.25)).sum()),
                                'median_qualified_score':b.loc[q,'qualified_score'].median(),'median_iou':b.max_raw_iou.median()})
for before,after in [('C','three'),('C','four'),('C','three_four'),('three','three_four'),('four','three_four')]:
    for label in classes:
        a=pair[pair['class']==label]
        for size in size_names:
            b=subset(a,size)
            for video,h in [('all',b),*b.groupby('video')]:
                gained=~h[before+'_hit']&h[after+'_hit']; lost=h[before+'_hit']&~h[after+'_hit']
                q=(h[before+'_max_raw_iou']>=.5)&(h[after+'_max_raw_iou']>=.5)
                select=h[gained&q]; lostq=h[lost&q]
                trans.append({'before':before,'after':after,'class':label,'size':size,'video':video,'n':len(h),'gained':int(gained.sum()),'lost':int(lost.sum()),
                              'net':int(gained.sum()-lost.sum()),'gained_both_qualified':len(select),'gained_score_before':select[before+'_qualified_score'].median(),
                              'gained_score_after':select[after+'_qualified_score'].median(),'gained_best_P2':int((select[after+'_best_raw_stage']=='P2').sum()),
                              'lost_both_qualified':len(lostq),'lost_score_before':lostq[before+'_qualified_score'].median(),'lost_score_after':lostq[after+'_qualified_score'].median()})
for f,rows in [('official_comparison',official),('detection_summary',det_summary),('false_candidates',fp_summary),('coco_size',sizes),('paired_transitions',trans)]: save(f,rows)


def xyxy(b):
    x,y,w,h=b; return np.array([x,y,x+w,y+h],dtype=float)


def overlaps(box,boxes):
    if not len(boxes):return np.zeros(0)
    wh=np.maximum(np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2]),0)
    inter=wh[:,0]*wh[:,1]; area=np.prod(box[2:]-box[:2]); areas=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    return inter/(area+areas-inter+1e-7)


budget_rows=[]; budgets={}
for mode in modes:
    gt=json.loads((official_dirs[mode]/'ground_truth.json').read_text())
    pred=json.loads((official_dirs[mode]/'predictions.json').read_text())
    gtb=defaultdict(list); pb=defaultdict(list)
    for a in gt['annotations']:gtb[a['image_id']].append(a)
    for a in pred:pb[a['image_id']].append(a)
    events=defaultdict(list)
    for imgid,preds in pb.items():
        truth=gtb[imgid]; boxes=np.array([xyxy(t['bbox']) for t in truth]).reshape(-1,4)
        cls=np.array([t['category_id'] for t in truth]); matched=np.zeros(len(truth),dtype=bool)
        for a in sorted(preds,key=lambda x:-x['score']):
            ids=np.flatnonzero((cls==a['category_id'])&~matched); iou=overlaps(xyxy(a['bbox']),boxes[ids]); idx=-1
            if len(iou) and iou.max()>=.5:
                idx=int(ids[iou.argmax()]); matched[idx]=True
            area=truth[idx]['area'] if idx>=0 else -1
            events[a['category_id']].append({'score':a['score'],'tp':idx>=0,'tiny':0<=area<256,'small_combined':0<=area<1024})
    for cat,label in enumerate(classes,1):
        ev=pd.DataFrame(events[cat]).sort_values('score',ascending=False)
        fixed=ev[ev.score>=.25]; fixed_fp=int((~fixed.tp).sum())
        if mode=='C':budgets[label]=fixed_fp
        steps=ev.assign(false=~ev.tp).groupby('score',sort=False).agg(fp=('false','sum'),tp=('tp','sum'),tiny=('tiny','sum'),small_combined=('small_combined','sum')).cumsum()
        ok=steps[steps.fp<=budgets[label]]
        row=ok.iloc[-1]
        budget_rows.append({'mode':mode,'class':label,'budget':budgets[label],'actual_fp':int(row.fp),'hits':int(row.tp),'tiny_hits':int(row.tiny),'small_combined_hits':int(row.small_combined),
                            'threshold':float(ok.index[-1]),'fixed_hits':int(fixed.tp.sum()),'fixed_FP':fixed_fp})
save('equal_fp_budget_batch1',budget_rows)

probe=[]; spatial=[]
layers=['AlignedIR_P3','AlignedIR_P4','Fused_P2','Fused_P3','Fused_P4','Neck_P2','Neck_P3','Neck_P4','HeadCls_P2','HeadCls_P3','HeadCls_P4']
for mode in modes:
    probe.extend(read(mode,'probe').assign(mode=mode).to_dict('records'))
    f=read(mode,'spatial'); f=f[f.layer.isin(layers)]
    for label in (*classes,'unannotated_background'):
        a=f[f['class']==label]
        for size in ('all','tiny','small_combined'):
            b=a if size=='all' else a[a.area<256] if size=='tiny' else a[a.area<1024]
            for layer,h in b.groupby('layer'):
                spatial.append({'mode':mode,'class':label,'size':size,'layer':layer,'n':len(h),'median_relative_rms':h.relative_rms.median(),'median_spatial_variation':h.relative_spatial_variation.median()})
save('probe',probe);save('spatial_summary',spatial)

fig,axes=plt.subplots(1,2,figsize=(11,5.8),constrained_layout=True)
pr=pd.DataFrame(probe)
for ax,task in zip(axes,['fire_background','person_background']):
    table=pr[(pr.task==task)&(pr.layer.isin(layers))].pivot(index='layer',columns='mode',values='test_ba').reindex(layers)[list(modes)]*100
    v=table.to_numpy(); im=ax.imshow(v,vmin=50,vmax=100,cmap='YlGnBu',aspect='auto')
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):ax.text(j,i,f'{v[i,j]:.1f}',ha='center',va='center',color='white' if v[i,j]>82 else 'black',fontsize=8)
    ax.set_xticks(range(4),[names[m] for m in modes]);ax.set_yticks(range(len(layers)),layers);ax.set_title(task.replace('_',' vs '))
fig.colorbar(im,ax=axes.ravel().tolist(),label='TEST balanced accuracy (%)',shrink=.9)
fig.savefig(OUT/'readability.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
d=pd.DataFrame(official).set_index('mode')[['overall_AP','fire_AP','person_AP']];d.index=[names[i] for i in d.index]
d.plot.bar(ax=ax,color=['#4d739d','#dc8b43','#438b73'],rot=0)
for bars in ax.containers:ax.bar_label(bars,fmt='%.2f',fontsize=8)
ax.set_ylabel('COCO AP50-95 (%)');ax.set_xlabel('');fig.savefig(OUT/'official_AP.png',dpi=180);plt.close(fig)
(OUT/'verification.json').write_text(json.dumps({'regions':regions,'groups':{m:read(m,'fusion_sources','json') for m in modes}},indent=2))
print(pd.DataFrame(official).to_string(index=False));print(pd.DataFrame(focus_rows).to_string(index=False));print(pd.DataFrame(budget_rows).to_string(index=False));print('SUMMARY COMPLETE')
