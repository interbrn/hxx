"""Pair existing target-level feature-response changes with detection outcomes. CPU only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('/home/huangxinxin/undergraduate-github')/'runs/detect'
BASE=ROOT/'temporal_cde_diagnostics_20261218/full1'
NEW=ROOT/'temporal_cross3_fixed_diagnostics'
OUT=Path(sys.argv[1]);OUT.mkdir(exist_ok=False)
locations={'C':BASE}
for lane,m in enumerate(('two_fixed','two_five_fixed','two_four_fixed')):
    locations[m]=NEW/f'full{lane}'
display={}
pair=pd.read_csv(NEW/'summary/paired_targets.csv')
base=pd.read_csv(BASE/'C_spatial.csv')
layers=[f'{kind}_P{p}' for kind in ('Fused','Neck','HeadCls') for p in range(2,6)]
keys=['frame','class','video'];counts=[];rows=[]


def rate(mask,condition):
    n=int(mask.sum());return float((mask&condition).sum()/n) if n else np.nan


def rank_corr(x,y):
    if len(x)<3 or x.nunique()<2 or y.nunique()<2:return np.nan
    return float(x.rank().corr(y.rank()))


for model,folder in locations.items():
    if model=='C':continue
    src=json.loads((folder/f'{model}_fusion_sources.json').read_text())
    spatial=pd.read_csv(folder/f'{model}_spatial.csv')
    model_name=display.get(model,model)
    for layer in layers:
        p=layer[-2:];cross=src[p]!=p
        left=base[base.layer==layer].reset_index(drop=True);right=spatial[spatial.layer==layer].reset_index(drop=True)
        assert left[keys].equals(right[keys]) and np.allclose(left.area,right.area),(model,layer,'ROI mismatch')
        d=right.relative_spatial_variation-left.relative_spatial_variation
        for c in ('fire','person','unannotated_background'):
            mask=left['class']==c;counts.append(dict(model=model_name,layer=layer,cross=cross,category=c,n=int(mask.sum()),increased_fraction=float((d[mask]>0).mean()),median_delta=float(d[mask].median()),median_C=float(left.loc[mask,'relative_spatial_variation'].median()),median_variant=float(right.loc[mask,'relative_spatial_variation'].median()),median_RMS_delta=float((right.loc[mask,'relative_rms']-left.loc[mask,'relative_rms']).median())))
        positive=left['class']!='unannotated_background';t=left.loc[positive].reset_index(drop=True)
        assert t[keys].equals(pair[keys]) and np.allclose(t.area,pair.area),(model,layer,'target mismatch')
        z=pair[['class','size','video','C_hit','C_max_raw_iou','C_qualified_score',f'{model}_hit',f'{model}_max_raw_iou',f'{model}_qualified_score']].copy()
        z.columns=['category','size','video','base_hit','base_iou','base_score','hit','iou','score']
        z['delta']=d[positive].reset_index(drop=True);z['inc']=z.delta>0;z['gained']=~z.base_hit&z.hit;z['lost']=z.base_hit&~z.hit
        z['qual']=(z.base_iou>=.5)&(z.iou>=.5);z['score_delta']=z.score-z.base_score;z['iou_delta']=z.iou-z.base_iou
        for c,g in z.groupby('category'):
            for size,h in [('all',g),*list(g.groupby('size'))]:
                a=h.inc;M=~h.base_hit;H=h.base_hit;qualified=h.qual
                rows.append(dict(model=model_name,layer=layer,cross=cross,category=c,size=size,n=len(h),increased=int(a.sum()),
                                 increased_gained=int((a&h.gained).sum()),increased_lost=int((a&h.lost).sum()),gained=int(h.gained.sum()),lost=int(h.lost.sum()),
                                 gain_rate_if_increased=rate(a&M,h.gained),gain_rate_if_not=rate(~a&M,h.gained),
                                 lose_rate_if_increased=rate(a&H,h.lost),lose_rate_if_not=rate(~a&H,h.lost),
                                 median_delta_gained=h.loc[h.gained,'delta'].median(),median_delta_lost=h.loc[h.lost,'delta'].median(),
                                 median_delta_all=h.delta.median(),median_score_delta=h.loc[qualified,'score_delta'].median(),
                                 spearman_score=rank_corr(h.loc[qualified,'delta'],h.loc[qualified,'score_delta']),spearman_iou=rank_corr(h.delta,h.iou_delta)))
pd.DataFrame(counts).to_csv(OUT/'roi_change.csv',index=False)
pd.DataFrame(rows).to_csv(OUT/'target_outcome_association.csv',index=False)
print('COMPLETE',OUT,len(rows),'rows; all paired ROIs verified')
