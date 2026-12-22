"""Summarize single and joint-context P3-P5 contributions, same targets and same FP budgets."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
src,out=args.input,args.output
out.mkdir(parents=True,exist_ok=True)
mode_dirs={m:src/'P3' for m in ('H','L_input','L_feature','P345_low_fine')}
for level in (3,4,5):
    mode_dirs[f'P{level}_low_fine']=src/f'P{level}'
    other=''.join(str(i) for i in (3,4,5) if i!=level)
    mode_dirs[f'P{other}_low_fine']=src/f'P{level}'
modes=('H','L_input','L_feature','P3_low_fine','P4_low_fine','P5_low_fine','P34_low_fine','P35_low_fine','P45_low_fine','P345_low_fine')
labels=('fire','person')
manifests={f'P{i}':json.loads((src/f'P{i}'/'manifest.json').read_text()) for i in (3,4,5)}
for name,manifest in manifests.items():
    assert manifest['frames']==517 and manifest['n_targets']==822 and manifest['parameters_unchanged']
    assert max(manifest['max_verification_errors'].values())<1e-5
    assert all(v['hit_mismatch']==0 for v in manifest['baseline_replay'].values())
    assert manifest['weight_sha256']==manifests['P3']['weight_sha256'] and manifest['test_sha256']==manifests['P3']['test_sha256']
targets={m:pd.read_csv(mode_dirs[m]/f'{m}_targets.csv') for m in modes}
fp={m:pd.read_csv(mode_dirs[m]/f'{m}_fp.csv').groupby('class').fp.sum() for m in modes}
aps={m:pd.read_csv(mode_dirs[m]/f'{m}_coco.csv') for m in modes}

# Replicate the joint baseline on each GPU and compare with the previous combined intervention.
previous=src.parent/'temporal19_p2_restoration_20261220'/'full_complement'
joint_verification={}
for folder in [src/'P4',src/'P5',previous]:
    a=pd.read_csv(folder/'P345_low_fine_targets.csv')
    b=targets['P345_low_fine']
    pair=a.merge(b,on=['frame','target','class'],validate='one_to_one',suffixes=('_a','_b'))
    assert len(pair)==822
    stats={'hit_mismatch':int((pair.hit_a!=pair.hit_b).sum()),
           'score_max_error':float((pair.qualified_score_a-pair.qualified_score_b).abs().max()),
           'iou_max_error':float((pair.max_raw_iou_a-pair.max_raw_iou_b).abs().max())}
    assert stats['hit_mismatch']==0 and max(stats['score_max_error'],stats['iou_max_error'])<2e-5,stats
    joint_verification[str(folder)]=stats


def save(name,rows):
    pd.DataFrame(rows).to_csv(out/name,index=False,encoding='utf-8-sig')


keys=['frame','target','class','video','area','size','short_edge']
fields=['hit','max_raw_iou','qualified_score','best_raw_stage','P2_score','fixed_low_anchor_score','fixed_low_anchor_iou']
paired=targets['L_feature'][keys+fields].rename(columns={f:'L_feature_'+f for f in fields})
for mode in modes:
    if mode=='L_feature':
        continue
    paired=paired.merge(targets[mode][keys+fields].rename(columns={f:mode+'_'+f for f in fields}),on=keys,validate='one_to_one')
assert len(paired)==822
focus=paired[(paired['class']=='person')&(paired.area<1024)&paired.H_hit&~paired.L_feature_hit].copy()
assert len(focus)==13 and (focus.L_feature_max_raw_iou>=.5).all() and (focus.L_feature_qualified_score<.25).all() and (focus.L_feature_best_raw_stage=='P2').all()
focus['frame_id']=focus.frame.map(lambda x:Path(x).stem)
save('all_paired_targets.csv',paired)
save('focus_13.csv',focus)

focus_rows=[]
for mode in modes:
    score=focus[mode+'_qualified_score']
    anchor=focus[mode+'_fixed_low_anchor_score']
    focus_rows.append({'mode':mode,'n':len(focus),'hits':int(focus[mode+'_hit'].sum()),
                       'score_ge_025_and_iou_ge_05':int((score>=.25).sum()),
                       'has_qualified_box':int((focus[mode+'_max_raw_iou']>=.5).sum()),
                       'median_score':float(score.median()),'median_iou':float(focus[mode+'_max_raw_iou'].median()),
                       'median_P2_qualified_score':float(focus[mode+'_P2_score'].median()),
                       'median_fixed_low_anchor_score':float(anchor.median()),
                       'median_fixed_low_anchor_iou':float(focus[mode+'_fixed_low_anchor_iou'].median()),
                       'fixed_anchor_score_improved':int((anchor>focus.L_feature_fixed_low_anchor_score).sum()),
                       'median_paired_score_change':float((score-focus.L_feature_qualified_score).median())})
save('focus_summary.csv',focus_rows)

metrics=[]
for mode in modes:
    for label in labels:
        data=paired[paired['class']==label]
        for size in ('all','tiny','small','small_combined','medium','large'):
            a=data if size=='all' else data[data.area<1024] if size=='small_combined' else data[data['size']==size]
            base=a.L_feature_hit
            hit=a[mode+'_hit']
            ap=aps[mode][(aps[mode]['class']==label)&(aps[mode].area==size)]
            metrics.append({'mode':mode,'class':label,'size':size,'n':len(a),'hit':int(hit.sum()),'gained_vs_L_feature':int((hit&~base).sum()),
                            'lost_vs_L_feature':int((~hit&base).sum()),'net_hit_vs_L_feature':int(hit.sum()-base.sum()),
                            'median_score':a[mode+'_qualified_score'].median(),'median_iou':a[mode+'_max_raw_iou'].median(),
                            'AP':ap.AP.iloc[0] if len(ap) else np.nan,'AP75':ap.AP75.iloc[0] if len(ap) else np.nan,
                            'false_candidates':int(fp[mode][label]) if size=='all' else np.nan})
save('metrics.csv',metrics)


def xyxy(b):
    x,y,w,h=b
    return np.array([x,y,x+w,y+h],dtype=float)


def overlaps(box,boxes):
    if len(boxes)==0:
        return np.zeros(0)
    wh=np.maximum(np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2]),0)
    inter=wh[:,0]*wh[:,1]
    area=np.prod(box[2:]-box[:2]); areas=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    return inter/(area+areas-inter+1e-7)


# Match once in descending score order, then evaluate at the same false-candidate budget.
gt=json.loads((mode_dirs['L_feature']/'annotations.json').read_text())
gt_by_image=defaultdict(list)
for a in gt['annotations']:
    gt_by_image[a['image_id']].append(a)
focus_keys=set(zip(focus.frame,focus.target))
image_names={im['id']:im['file_name'] for im in gt['images']}
budget_rows=[]
for mode in modes:
    prediction=json.loads((mode_dirs[mode]/f'{mode}_pred.json').read_text())
    by_image=defaultdict(list)
    for pred in prediction:
        by_image[pred['image_id']].append(pred)
    events=defaultdict(list)
    for imgid,preds in by_image.items():
        truth=gt_by_image[imgid]
        boxes=np.array([xyxy(t['bbox']) for t in truth]).reshape(-1,4)
        category=np.array([t['category_id'] for t in truth])
        matched=np.zeros(len(truth),dtype=bool)
        scores=np.array([x['score'] for x in preds])
        for idx in np.argsort(-scores):
            pred=preds[idx]
            c=pred['category_id']
            ids=np.flatnonzero((category==c)&~matched)
            iou=overlaps(xyxy(pred['bbox']),boxes[ids])
            target=-1
            if len(iou) and iou.max()>=.5:
                target=int(ids[iou.argmax()]); matched[target]=True
            events[c].append({'score':pred['score'],'tp':target>=0,'focus':(image_names[imgid],target) in focus_keys if target>=0 else False})
    for c,label in enumerate(labels,1):
        ev=pd.DataFrame(events[c]).sort_values('score',ascending=False)
        base_budget=int(fp['L_feature'][label])
        fixed=ev[ev.score>=.25]
        fixed_fp=int((~fixed.tp).sum())
        fixed_hit=int(fixed.tp.sum())
        assert fixed_fp==int(fp[mode][label]) and fixed_hit==int(targets[mode][targets[mode]['class']==label].hit.sum()), (mode,label,fixed_fp,fixed_hit)
        # Include complete score-tie groups; do not split identical confidence values.
        steps=ev.assign(false=~ev.tp).groupby('score',sort=False).agg(fp=('false','sum'),tp=('tp','sum'),focus=('focus','sum')).cumsum()
        feasible=steps[steps.fp<=base_budget]
        if len(feasible):
            row=feasible.iloc[-1]; threshold=float(feasible.index[-1])
            hits,actual_fp,focus_hits=int(row.tp),int(row.fp),int(row.focus)
        else:
            hits,actual_fp,focus_hits,threshold=0,0,0,1.0
        budget_rows.append({'mode':mode,'class':label,'baseline_fp_budget':base_budget,'actual_fp':actual_fp,
                            'hits':hits,'focus_hits':focus_hits,'confidence_threshold':threshold})
save('equal_fp_budget.csv',budget_rows)

# Direct effect: one layer restored from the coarse baseline. Conditional effect: joint minus its leave-one-out counterpart.
contributions=[]
for level in (3,4,5):
    single=f'P{level}_low_fine'
    other=''.join(str(i) for i in (3,4,5) if i!=level)
    complement=f'P{other}_low_fine'
    for context,before,after in [('single','L_feature',single),('joint_context',complement,'P345_low_fine')]:
        score=focus[after+'_qualified_score']-focus[before+'_qualified_score']
        anchor=focus[after+'_fixed_low_anchor_score']-focus[before+'_fixed_low_anchor_score']
        before_hits=focus[before+'_hit']; after_hits=focus[after+'_hit']
        row={'layer':f'P{level}','context':context,'before':before,'after':after,'median_paired_score_delta':float(score.median()),
             'median_fixed_anchor_delta':float(anchor.median()),'fixed_anchor_improved':int((anchor>0).sum()),
             'focus_hits_before':int(before_hits.sum()),'focus_hits_after':int(after_hits.sum()),
             'focus_gained':int((after_hits&~before_hits).sum()),'focus_lost':int((before_hits&~after_hits).sum())}
        for label in labels:
            row[label+'_AP_delta_pp']=float((aps[after][(aps[after]['class']==label)&(aps[after].area=='all')].AP.iloc[0]-aps[before][(aps[before]['class']==label)&(aps[before].area=='all')].AP.iloc[0])*100)
        contributions.append(row)
save('layer_contributions.csv',contributions)

# The earlier same-weight probes used the complete IR source tensors actually passed to the same-layer fusion module.
old=src.parent/'temporal19_downsampling_control_20261220'/'reference_summary'
probe=pd.read_csv(old/'probe.csv')
sp=pd.read_csv(old/'spatial_summary.csv')
source_info=[]
for level in (3,4,5):
    for label in labels:
        for route in ('L_feature','L_input'):
            key=f'Aligned_P{level}'
            a=probe[(probe.layer==key)&(probe.task==label+'_background')&(probe.route==route)]
            b=sp[(sp.layer==key)&(sp['class']==label)&(sp['size']=='small_combined')&(sp.route==route)]
            assert len(a)==len(b)==1
            source_info.append({'layer':f'P{level}','class':label,'route':route,'category_balanced_accuracy':float(a.test_ba.iloc[0]),
                                'small_target_gradient':float(b.relative_gradient.iloc[0]),'small_target_local_contrast':float(b.local_contrast.iloc[0])})
save('source_info.csv',source_info)

spatial_keys=['frame','target','class','layer']
spatial_base=pd.read_csv(mode_dirs['L_feature']/'L_feature_p2_spatial.csv')
spatial_rows=[]
for mode in modes:
    a=pd.read_csv(mode_dirs[mode]/f'{mode}_p2_spatial.csv').merge(spatial_base,on=spatial_keys,validate='one_to_one',suffixes=('_now','_base'))
    assert len(a)==822*3
    a['is_focus']=[(frame,target) in focus_keys and label=='person' for frame,target,label in zip(a.frame,a.target,a['class'])]
    for scope in ('focus','all_person','all_fire'):
        b=a[a.is_focus] if scope=='focus' else a[a['class']==('person' if scope=='all_person' else 'fire')]
        for layer,v in b.groupby('layer'):
            spatial_rows.append({'mode':mode,'scope':scope,'layer':layer,'n':len(v),'median_local_contrast':v.local_contrast_now.median(),
                                 'median_paired_contrast_delta':(v.local_contrast_now-v.local_contrast_base).median(),
                                 'median_relative_gradient':v.relative_gradient_now.median(),'median_paired_gradient_delta':(v.relative_gradient_now-v.relative_gradient_base).median(),
                                 'median_relative_rms':v.relative_rms_now.median()})
save('p2_spatial_chain.csv',spatial_rows)

fig,ax=plt.subplots(figsize=(13,5),constrained_layout=True)
order=focus.sort_values(['video','frame','target'])
x=np.arange(len(order))
series=[('L_feature','#8c9299','Low baseline'),('P3_low_fine','#3476a9','P3 only'),('P4_low_fine','#d1863d','P4 only'),('P5_low_fine','#74569e','P5 only'),('P345_low_fine','#408b71','P3+P4+P5')]
width=.85/len(series)
for i,(mode,color,n) in enumerate(series):
    ax.bar(x+(i-(len(series)-1)/2)*width,order[mode+'_qualified_score'],width,color=color,label=n)
ax.axhline(.25,color='#aa4444',linestyle='--',label='Confidence threshold 0.25')
ax.set_xticks(x,[f'{Path(s).stem.replace("_frame_","-")} #{t}' for s,t in zip(order.frame,order.target)],rotation=35,ha='right')
ax.set_ylabel('Highest score of raw boxes with IoU ≥ 0.5'); ax.set_ylim(0,1); ax.legend(ncol=3,fontsize=9)
fig.savefig(out/'focus_scores.png',dpi=180); plt.close(fig)

fig,ax=plt.subplots(figsize=(12,4.5),constrained_layout=True)
a=pd.DataFrame(metrics); a=a[a['size']=='all'].pivot(index='mode',columns='class',values='AP').reindex(modes)*100
a['overall']=a.mean(axis=1)
a[['overall','fire','person']].plot.bar(ax=ax,color=['#5179a4','#d1863d','#408b71'],rot=15)
for container in ax.containers: ax.bar_label(container,fmt='%.1f',fontsize=9)
ax.set_ylabel('COCO AP50-95 (%)'); ax.set_xlabel('')
fig.savefig(out/'detection_ap.png',dpi=180); plt.close(fig)
con=pd.DataFrame(contributions)
fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True,sharey=True)
for ax,(context,title) in zip(axes,[('single','Single layer from coarse baseline'),('joint_context','Joint P345 minus omitted layer')]):
    rows=con[con.context==context]
    bars=ax.bar(rows.layer,rows.median_fixed_anchor_delta,color=['#3476a9','#d1863d','#74569e'])
    ax.axhline(0,color='#555555',linewidth=.8); ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.set_title(title); ax.set_ylabel('Median paired fixed-anchor score change')
axes[0].set_ylim(min(0,con.median_fixed_anchor_delta.min()*1.2),con.median_fixed_anchor_delta.max()*1.20)
fig.savefig(out/'layer_contribution.png',dpi=180); plt.close(fig)
(out/'verification.json').write_text(json.dumps({'jobs':manifests,'joint_replay':joint_verification},indent=2))
print(pd.DataFrame(focus_rows).to_string(index=False)); print(pd.DataFrame(budget_rows).to_string(index=False)); print('Summary complete',out)
