"""Summarize matched targets, per-layer statistics and fixed/independent probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--c', type=Path, required=True)
parser.add_argument('--e', type=Path, required=True)
parser.add_argument('--reference', type=Path)
parser.add_argument('--reference-only', action='store_true')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
group_dir = {'C': args.c, 'E': args.e}
if args.reference_only:
    assert args.reference
    group_dir = {'A_ratio1':args.reference}
elif args.reference:
    group_dir['A_ratio1'] = args.reference
routes = ('H', 'L_input', 'L_feature')
comparisons = (('H', 'L_input'), ('L_input', 'L_feature'), ('H', 'L_feature'))
classes = ('fire', 'person')
sizes = ('all', 'tiny', 'small', 'small_combined', 'medium', 'large')
layer_order = ['IR_input', *[f'IR_P{p}' for p in range(1, 6)], *[f'{stage}_P{p}' for stage in ('Aligned','Fused','Neck','HeadCls') for p in range(2,6)]]


def csv(name, rows):
    pd.DataFrame(rows).to_csv(out/name, index=False, encoding='utf-8-sig')


def subset(frame, size):
    if size == 'all':
        return frame
    if size == 'small_combined':
        return frame[frame['area'] < 1024]
    return frame[frame['size'] == size]


def load(group, name):
    return pd.read_csv(group_dir[group]/(group+'_'+name+'.csv'))


def median(series):
    return float(series.median()) if len(series) else np.nan


manifests = {g: json.loads((path/(g+'_manifest.json')).read_text()) for g,path in group_dir.items()}
if not args.reference_only:
    assert manifests['C']['regions'] == manifests['E']['regions']
    assert manifests['C']['selected'] == manifests['E']['selected'] == {'train':640,'val':320,'test':1713}
if args.reference:
    assert manifests['A_ratio1']['selected']['test'] == 517
for manifest in manifests.values():
    assert max(manifest[k] for k in ('max_native_canvas_error', 'max_low_area_error', 'max_rgb_error', 'max_native_replay_error')) < 1e-5
(out/'verification.json').write_text(json.dumps(manifests, indent=2))
ap, coverage, transitions, loss_stats, detail_spatial, probe, fixed_probe, spatial, associations = [], [], [], [], [], [], [], [], []

for group in group_dir:
    target = {r: load(group, r+'_targets') for r in routes}
    for route in routes:
        ap.extend(load(group, route+'_coco').assign(group=group, route=route).to_dict('records'))
        fps = load(group, route+'_fp').groupby('class')['fp'].sum()
        for label in classes:
            for size in sizes:
                t = subset(target[route][target[route]['class'] == label], size)
                coverage.append({'group':group,'route':route,'class':label,'size':size,'n':len(t),'hits':int(t.hit.sum()),
                                 'hit_rate':float(t.hit.mean()),'median_score':median(t.qualified_score),'median_iou':median(t.max_raw_iou),
                                 'false_candidates':int(fps[label]) if size=='all' else np.nan})
    probe.extend(load(group,'probe').rename(columns={'modality':'route'}).assign(group=group).to_dict('records'))
    fixed_probe.extend(load(group,'frozen_probe').assign(group=group).to_dict('records'))
    joined_targets = {}
    for first,second in comparisons:
        # Every row is identified by original file and ground-truth index.
        t = target[first].merge(target[second],on=['frame','target','class','video','area','size','short_edge'],suffixes=('_before','_after'),validate='one_to_one')
        assert len(t) == len(target[first]) == len(target[second])
        if group in ('C','E'):
            assert len(t)==2749
        t['lost'] = t.hit_before & ~t.hit_after
        t['gained'] = ~t.hit_before & t.hit_after
        t['reason'] = np.select([t.max_raw_iou_after < .5, t.qualified_score_after < .25], ['localization','score'], default='postprocess_or_matching')
        t['score_delta'] = t.qualified_score_after-t.qualified_score_before
        t['iou_delta'] = t.max_raw_iou_after-t.max_raw_iou_before
        t['transition'] = np.select([t.lost,t.gained,t.hit_before&t.hit_after], ['lost','gained','both_hit'],default='both_miss')
        joined_targets[(first,second)] = t
        for label in classes:
            all_label = t[t['class'] == label]
            for size in sizes:
                ts = subset(all_label,size)
                for video, v in [('all',ts), *ts.groupby('video')]:
                    lost = v[v.lost]
                    commonq = lost[(lost.max_raw_iou_before>=.5)&(lost.max_raw_iou_after>=.5)]
                    transitions.append({'group':group,'comparison':first+'→'+second,'class':label,'size':size,'video':video,
                                        'n':len(v),'hit_before':int(v.hit_before.sum()),'hit_after':int(v.hit_after.sum()),
                                        'lost':len(lost),'gained':int(v.gained.sum()),'net':int(v.gained.sum()-len(lost)),
                                        'lost_score':int((lost.reason=='score').sum()),'lost_localization':int((lost.reason=='localization').sum()),
                                        'lost_postprocess':int((lost.reason=='postprocess_or_matching').sum()),'common_qualified_lost':len(commonq),
                                        'common_qualified_score_before':median(commonq.qualified_score_before),'common_qualified_score_after':median(commonq.qualified_score_after),
                                        'lost_iou_before':median(lost.max_raw_iou_before),'lost_iou_after':median(lost.max_raw_iou_after)})
                    if video=='all':
                        for stage in range(2,6):
                            loss_stats.append({'group':group,'comparison':first+'→'+second,'class':label,'size':size,'stage':f'P{stage}',
                                               'lost_n':len(lost),'lost_best_stage_before':int((lost.best_raw_stage_before==f'P{stage}').sum()),
                                               'lost_best_stage_after':int((lost.best_raw_stage_after==f'P{stage}').sum()),
                                               'median_lost_stage_score_before':median(lost[f'P{stage}_score_before']),
                                               'median_lost_stage_score_after':median(lost[f'P{stage}_score_after'])})
        t.to_csv(out/f'{group}_{first}_{second}_paired_targets.csv',index=False,encoding='utf-8-sig')
    feature = {r: load(group,r+'_spatial') for r in routes}
    keys = ['frame','target','class','video','area','size','layer']
    for route,f in feature.items():
        for label in (*classes,'unannotated_background'):
            for size in sizes:
                fs = subset(f[f['class']==label],size)
                for layer,v in fs.groupby('layer'):
                    spatial.append({'group':group,'route':route,'class':label,'size':size,'layer':layer,'n':len(v),
                                    **{m:median(v[m]) for m in ('relative_rms','spatial_variation','relative_gradient','local_contrast')}})
    for first,second in comparisons:
        f = feature[first].merge(feature[second],on=keys,suffixes=('_before','_after'),validate='one_to_one')
        assert len(f)==len(feature[first])==len(feature[second])
        t = joined_targets[first,second][['frame','target','class','transition','score_delta','iou_delta']]
        f = f.merge(t,on=['frame','target','class'],how='left',validate='many_to_one')
        for metric in ('relative_rms','spatial_variation','relative_gradient','local_contrast'):
            f[metric+'_delta'] = f[metric+'_after']-f[metric+'_before']
        for label in (*classes,'unannotated_background'):
            for size in sizes:
                fs = subset(f[f['class']==label],size)
                for layer,v in fs.groupby('layer'):
                    detail_spatial.append({'group':group,'comparison':first+'→'+second,'class':label,'size':size,'layer':layer,'n':len(v),
                                           **{m+'_before':median(v[m+'_before']) for m in ('relative_rms','spatial_variation','relative_gradient','local_contrast')},
                                           **{m+'_after':median(v[m+'_after']) for m in ('relative_rms','spatial_variation','relative_gradient','local_contrast')},
                                           **{m+'_median_delta':median(v[m+'_delta']) for m in ('relative_rms','spatial_variation','relative_gradient','local_contrast')},
                                           'gradient_decreased_fraction':float((v.relative_gradient_delta<0).mean())})
                    if label not in classes:
                        continue
                    for outcome in ('lost','gained','both_hit','both_miss'):
                        w=v[v.transition==outcome]
                        associations.append({'group':group,'comparison':first+'→'+second,'class':label,'size':size,'layer':layer,'transition':outcome,'n':len(w),
                                             'median_score_delta':median(w.score_delta), 'median_iou_delta':median(w.iou_delta),
                                             **{m+'_median_delta':median(w[m+'_delta']) for m in ('relative_rms','spatial_variation','relative_gradient','local_contrast')}})

for name,rows in [('coco_size.csv',ap),('detection_summary.csv',coverage),('paired_transitions.csv',transitions),('lost_stage_scores.csv',loss_stats),
                  ('probe.csv',probe),('frozen_probe.csv',fixed_probe),('spatial_summary.csv',spatial),('paired_spatial.csv',detail_spatial),('feature_detection_chain.csv',associations)]:
    csv(name,rows)

ap_df = pd.DataFrame(ap)
fig,axes=plt.subplots(1,len(group_dir),figsize=(5*len(group_dir),4),constrained_layout=True,sharey=True,squeeze=False)
for ax,group in zip(axes.flat,group_dir):
    a=ap_df[(ap_df['group']==group)&(ap_df.area=='all')].pivot(index='route',columns='class',values='AP').reindex(routes)*100
    a['overall']=a.mean(axis=1)
    a[['overall','fire','person']].plot.bar(ax=ax,color=['#466b9a','#e38139','#368c76'],rot=0)
    ax.set_title(f'{group} frozen weights'); ax.set_ylabel('COCO AP50-95 (%)'); ax.set_xlabel('')
    for container in ax.containers: ax.bar_label(container,fmt='%.1f',fontsize=8)
fig.savefig(out/'detection_AP.png',dpi=180); plt.close(fig)

pr=pd.DataFrame(probe)
fig,axes=plt.subplots(len(group_dir),2,figsize=(11,3.5*len(group_dir)),constrained_layout=True,squeeze=False)
for ax,(group,task) in zip(axes.flat,[(g,t) for g in group_dir for t in ('fire_background','person_background')]):
    a=pr[(pr.group==group)&(pr.task==task)&pr.layer.isin(layer_order[:6])].pivot(index='layer',columns='route',values='test_ba').reindex(layer_order[:6])[list(routes)]*100
    values=a.to_numpy(); im=ax.imshow(values,vmin=45,vmax=100,cmap='YlGnBu',aspect='auto')
    for i in range(values.shape[0]):
        for j in range(values.shape[1]): ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='white' if values[i,j]>=82 else 'black',fontsize=9)
    ax.set_xticks(range(3),routes); ax.set_yticks(range(6),layer_order[:6]); ax.set_title(f'{group}: {task.replace("_"," vs ")}')
fig.colorbar(im,ax=axes.ravel().tolist(),label='TEST balanced accuracy (%)',shrink=.85)
fig.savefig(out/'source_readability.png',dpi=180); plt.close(fig)

sp=pd.DataFrame(spatial)
fig,axes=plt.subplots(len(group_dir),2,figsize=(11,3.5*len(group_dir)),constrained_layout=True,sharex=True,squeeze=False)
for ax,(group,label) in zip(axes.flat,[(g,c) for g in group_dir for c in classes]):
    a=sp[(sp.group==group)&(sp['class']==label)&(sp['size']=='small_combined')&sp.layer.isin(layer_order[:6])].pivot(index='layer',columns='route',values='relative_gradient').reindex(layer_order[:6])
    for route,color in zip(routes,['#476f9e','#db8c3b','#408d74']): ax.plot(a.index,a[route],marker='o',label=route,color=color)
    ax.set_title(f'{group}: {label}, area < 32²'); ax.set_ylabel('Median normalized local gradient'); ax.grid(alpha=.2); ax.legend()
fig.savefig(out/'shallow_spatial_gradient.png',dpi=180); plt.close(fig)
print('Summary complete:',out)
