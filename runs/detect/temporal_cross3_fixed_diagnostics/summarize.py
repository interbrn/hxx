"""Summarize all fourteen paired temporal19 models using verified layout names."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


root = Path(sys.argv[1]).resolve()
ab = Path(sys.argv[2]).resolve()
cde = Path(sys.argv[3]).resolve()
training = Path(sys.argv[4]).resolve()
previous = Path(sys.argv[5]).resolve()
out = root / 'summary'
out.mkdir(exist_ok=True)
modes = ('A','B','C','D','E','two_three_repeat','three','two_three','two_three_four','two_three_five','two_three_four_repeat','two_fixed','two_five_fixed','two_four_fixed')
new_modes=modes[5:]
dual_modes=modes[2:]
locations = {m: (cde, m) for m in ('C','D','E')}
locations.update(A=(ab, 'IR'), B=(ab, 'RGB'))
renamed={'two':'two_three_repeat','two_five':'two_three_five','two_four':'two_three_four_repeat'}
for lane, groups in enumerate([('two','two_four'),('three','two_five'),('two_three',),('two_three_four',)]):
    locations.update({renamed.get(m,m): (previous/f'full{lane}', m) for m in groups})
for lane,m in enumerate(('two_fixed','two_five_fixed','two_four_fixed')):
    locations[m]=(root/f'full{lane}',m)
comparisons=[(base,m) for base in ('C','D','E') for m in new_modes]+[('two_fixed',m) for m in ('two_four_fixed','two_five_fixed','two_three','two_three_five')]+[('two_five_fixed','two_three_five'),('two_four_fixed','two_three_four'),('two_three','two_three_four'),('two_three','two_three_five'),('C','D'),('C','E'),('D','E')]


def read(mode, name, ext='csv'):
    directory, prefix = locations[mode]
    path = directory / f'{prefix}_{name}.{ext}'
    if ext == 'json':
        return json.loads(path.read_text())
    return pd.read_csv(path)


def save(name, data):
    pd.DataFrame(data).to_csv(out / f'{name}.csv', index=False)


regions = {m: read(m, 'regions', 'json') for m in modes}
assert all(regions[m] == regions['A'] for m in modes), 'ROI cohort mismatch'
(out / 'region_signature.json').write_text(json.dumps(regions, indent=2))

# Exact frame/GT identity across all five models.
keys = ['frame', 'target', 'class', 'size', 'video']
det = {m: read(m, 'detections') for m in modes}
pair = det['A'][keys + ['area', 'short_edge']].copy()
for m, df in det.items():
    assert df[keys].equals(pair[keys]), f'Target mismatch in {m}'
    assert np.allclose(df.area, pair.area) and np.allclose(df.short_edge, pair.short_edge)
    for col in ('hit', 'max_raw_iou', 'qualified_score', 'best_raw_stage'):
        pair[f'{m}_{col}'] = df[col]
save('paired_targets', pair)

metrics = []
fps = []
size = []
for m in modes:
    metrics.append({'model': m, **read(m, 'ultralytics', 'json')})
    fps.append(read(m, 'fp').assign(model=m))
    size.append(read(m, 'coco_size').assign(model=m))
save('ultralytics_metrics', metrics)
official=pd.read_csv(training/'comparison_14.csv')
official['model']=official.group.replace({'temporal_ir':'A','temporal_rgb':'B','temporal_feature_up':'C','temporal_cross_all':'D','temporal_input_up':'E'})
save('official_comparison',official)
fp = pd.concat(fps, ignore_index=True)
save('false_candidates', fp.groupby(['model', 'class'], as_index=False).fp.sum())
size = pd.concat(size, ignore_index=True)
save('coco_size', size)

rows = []
for m, df in det.items():
    for category, g in df.groupby('class'):
        for group, buckets in [('all', [('all', g)]), ('size', g.groupby('size')), ('video', g.groupby('video'))]:
            for value, h in buckets:
                hit = h.hit.astype(bool)
                iou, score = h.max_raw_iou, h.qualified_score
                qualified = iou >= .5
                rows.append(dict(model=m, category=category, group=group, value=value, n=len(h),
                                 hits=int(hit.sum()), recall=hit.mean(), no_box=int((~hit & ~qualified).sum()),
                                 low_score=int((~hit & qualified & (score<.25)).sum()),
                                 postprocess_or_match=int((~hit & qualified & (score>=.25)).sum()),
                                 raw_box_qualified=int(qualified.sum()), median_max_iou=iou.median(),
                                 median_qualified_score=score[qualified].median()))
save('detection_summary', rows)

rows = []
for left, right in comparisons:
    for category, g in pair.groupby('class'):
        for group, buckets in [('all', [('all', g)]), ('size', g.groupby('size')), ('video', g.groupby('video'))]:
            for value, h in buckets:
                a, b = h[f'{left}_hit'], h[f'{right}_hit']
                bothq = (h[f'{left}_max_raw_iou']>=.5) & (h[f'{right}_max_raw_iou']>=.5)
                rows.append(dict(left=left, right=right, category=category, group=group, value=value, n=len(h),
                                 both=int((a&b).sum()), gained=int((~a&b).sum()), lost=int((a&~b).sum()),
                                 neither=int((~a&~b).sum()), net_hits=int(b.sum()-a.sum()),
                                 common_qualified=int(bothq.sum()),
                                 left_common_score=h.loc[bothq, f'{left}_qualified_score'].median(),
                                 right_common_score=h.loc[bothq, f'{right}_qualified_score'].median()))
save('paired_transitions', rows)

rows = []
for left, right in comparisons:
    for category, g in pair.groupby('class'):
        a,b = g[f'{left}_hit'],g[f'{right}_hit']
        for status, mask in [('gained',~a&b),('lost',a&~b),('both',a&b),('neither',~a&~b)]:
            h=g.loc[mask]
            li,ri=h[f'{left}_max_raw_iou'],h[f'{right}_max_raw_iou']
            ls,rs=h[f'{left}_qualified_score'],h[f'{right}_qualified_score']
            common=(li>=.5)&(ri>=.5)
            rows.append(dict(left=left,right=right,category=category,status=status,n=len(h),
                             left_iou_median=li.median(),right_iou_median=ri.median(),median_iou_delta=(ri-li).median(),
                             common_qualified=int(common.sum()),left_score_median=ls[common].median(),
                             right_score_median=rs[common].median(),median_score_delta=(rs[common]-ls[common]).median(),
                             gained_qualified=int(((li<.5)&(ri>=.5)).sum()),lost_qualified=int(((li>=.5)&(ri<.5)).sum())))
save('outcome_chain', rows)

rows = []
for category, h in pair.groupby('class'):
    a, b = h.A_hit, h.B_hit
    for m in modes[2:]:
        hit = h[f'{m}_hit']
        for origin, match in [('IR only', a&~b), ('RGB only', ~a&b), ('both', a&b), ('neither', ~a&~b)]:
            rows.append(dict(category=category, model=m, single_origin=origin, n=int(match.sum()),
                             hits=int((hit&match).sum()), recall=hit[match].mean()))
save('single_target_recovery', rows)

probe = pd.concat([read(m, 'probe').assign(model=m) for m in modes], ignore_index=True)
save('probe_summary', probe)
tasks = ['fire_background', 'person_background', 'fire_person']
stages = ['RGB source', 'IR source', 'IR aligned', 'Joint', 'Fused', 'Neck', 'Cls head', 'Box head']
rows = []
for m in modes[2:]:
    src = read(m, 'fusion_sources', 'json')
    values = probe[probe.model==m].set_index(['layer', 'task']).test_ba
    for p in range(2,6):
        level = f'P{p}'
        layers = [f'RGBBackbone_{level}', f'IRBackbone_{src[level]}', f'AlignedIR_{level}', f'Joint_{level}',
                  f'Fused_{level}', f'Neck_{level}', f'HeadCls_{level}', f'HeadBox_{level}']
        for task in tasks:
            v = [100*values.loc[(layer, task)] for layer in layers]
            row = dict(model=m, dest=level, ir_source=src[level], task=task, **dict(zip(stages,v)))
            row.update(joint_gain=v[3]-max(v[0],v[2]), fusion_delta=v[4]-v[3], ir_alignment_delta=v[2]-v[1],
                       total_to_head=v[6]-v[3])
            rows.append(row)
flow = pd.DataFrame(rows)
save('fusion_readout', flow)

spatial = pd.concat([read(m, 'spatial').assign(model=m) for m in modes], ignore_index=True)
sp = spatial.groupby(['model','layer','class'],as_index=False).agg(relative_rms=('relative_rms','median'),
    relative_spatial_variation=('relative_spatial_variation','median'), n=('relative_rms','size'))
bg=sp[sp['class']=='unannotated_background'][['model','layer','relative_rms']].rename(columns={'relative_rms':'background_rms'})
sp=sp.merge(bg,on=['model','layer']);sp['target_to_background_median_rms']=sp.relative_rms/sp.background_rms.clip(lower=1e-8)
save('spatial_summary', sp)

# One readable figure per destination level; every dual model is included.
for p in range(2,6):
    level=f'P{p}'
    fig, axs=plt.subplots(1,3,figsize=(21,10),constrained_layout=True)
    for ax,task,title in zip(axs,tasks,['Fire / background','Person / background','Fire / person']):
        f=flow[(flow.task==task)&(flow.dest==level)].set_index('model').loc[list(dual_modes)].reset_index()
        z=f[stages].to_numpy()
        im=ax.imshow(z,cmap='YlGnBu',vmin=50,vmax=100,aspect='auto')
        ax.set_xticks(range(len(stages)),stages,rotation=52,ha='right')
        ax.set_yticks(range(len(f)),[f'{m} (IR {src})' for m,src in zip(f.model,f.ir_source)] if ax==axs[0] else ['']*len(f))
        ax.set_title(title,fontsize=16)
        for i in range(len(z)):
            for j in range(len(stages)):
                ax.text(j,i,f'{z[i,j]:.1f}',ha='center',va='center',color='white' if z[i,j]>=82 else 'black',fontsize=9)
        ax.axhline(2.5,color='white',lw=3)
    fig.colorbar(im,ax=axs,shrink=.63,label='TEST balanced accuracy (%)')
    fig.suptitle(f'All dual-stream layouts | RGB {level} | source to detection head\n16-dimensional linear probes; identical target and background ROIs',fontsize=18)
    fig.savefig(out/f'readability_{level}.png',dpi=150);plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(14,7),constrained_layout=True)
for ax,field,title in zip(axs,['coco_AP50_95','fire_AP','person_AP'],['Overall','Fire','Person']):
    f=official.set_index('model').loc[list(dual_modes)]
    colors=['#9ba9b5','#7a8790','#cc9b6c']+['#007b81' if m=='two_three_five' else '#b68148' if m.endswith('_fixed') else '#6b929d' for m in new_modes]
    bars=ax.barh(list(dual_modes),f[field],color=colors)
    ax.bar_label(bars,fmt='%.2f',padding=3);ax.invert_yaxis();ax.set_xlim(0,58);ax.set_title(title);ax.set_xlabel('COCO AP50–95 (%)');ax.grid(axis='x',alpha=.18)
fig.suptitle('Official COCO comparison on the same 1,713 TEST pairs',fontsize=16)
fig.savefig(out/'detection_layouts.png',dpi=155);plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(14,7),constrained_layout=True)
for ax,category in zip(axs,['fire','person']):
    f=size[size['class']==category].pivot(index='model',columns='area',values='AP').loc[list(dual_modes),['tiny','small','medium','large']]*100
    z=f.to_numpy();im=ax.imshow(z,cmap='YlGnBu',vmin=0,vmax=85,aspect='auto')
    ax.set_yticks(range(len(f)),f.index);ax.set_xticks(range(4),['Tiny','Small','Medium','Large']);ax.set_title(category.title())
    for i in range(z.shape[0]):
        for j in range(z.shape[1]): ax.text(j,i,f'{z[i,j]:.1f}',ha='center',va='center',color='white' if z[i,j]>=55 else 'black')
    ax.axhline(2.5,color='white',lw=3)
fig.colorbar(im,ax=axs,shrink=.7,label='COCO AP50–95 (%)')
fig.suptitle('Detection AP by target size | identical TEST cohort\nLarge fire n=8; large person n=13',fontsize=16)
fig.savefig(out/'detection_by_size.png',dpi=155);plt.close(fig)

fig,axs=plt.subplots(2,4,figsize=(18,10),constrained_layout=True)
for i,category in enumerate(['fire','person']):
    for j,p in enumerate(range(2,6)):
        ax=axs[i,j];v=sp[(sp['class']==category)&sp.model.isin(dual_modes)].pivot(index='model',columns='layer',values='relative_spatial_variation')
        labels=[f'AlignedIR_P{p}',f'Fused_P{p}',f'Neck_P{p}',f'HeadCls_P{p}']
        z=v.loc[list(dual_modes),labels].to_numpy();im=ax.imshow(z,cmap='YlGnBu',vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(4),['IR aligned','Fused','Neck','Cls head'],rotation=50,ha='right');ax.set_yticks(range(len(dual_modes)),dual_modes if j==0 else ['']*len(dual_modes));ax.set_title(f'{category.title()} P{p}')
        for r in range(z.shape[0]):
            for c in range(z.shape[1]):ax.text(c,r,f'{z[r,c]:.2f}',ha='center',va='center',fontsize=9,color='white' if z[r,c]>.65 else 'black')
fig.colorbar(im,ax=axs,shrink=.66,label='Normalized within-ROI spatial response variation')
fig.suptitle('Spatial response variation from aligned IR feature to classification head',fontsize=17)
fig.savefig(out/'spatial_variation.png',dpi=150);plt.close(fig)

print('SUMMARY COMPLETE', out)
