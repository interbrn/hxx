"""Summarize candidate source readout and matched local causal perturbations."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(sys.argv[1]).resolve();out=root/'summary';out.mkdir(exist_ok=True)
src=root/'source_full';ref=root.parent/'temporal_cde_diagnostics_20261218/full1'
assert json.loads((src/'C_regions.json').read_text())==json.loads((ref/'C_regions.json').read_text())
p=pd.read_csv(src/'C_probe.csv');s=pd.read_csv(src/'C_spatial.csv')
stages=['P2','P3','P4','P5'];tasks=['fire_background','person_background','fire_person'];categories=['fire','person','unannotated_background']
readout=[];spatial=[]
for stage in stages:
    k=int(stage[1:]);layers={'RGB':f'RGBBackbone_{stage}','IR same native':f'IRBackbone_{stage}','IR cross native':f'IRBackbone_P{k-1}','IR same aligned':f'AlignedIR_{stage}','IR cross raw':f'CrossIR_{stage}','Joint same':f'Joint_{stage}','Joint cross':f'CrossJoint_{stage}'}
    for task in tasks:
        q=p[p.task==task].set_index('layer').test_ba;row={'destination':stage,'task':task,**{name:100*q.loc[layer] for name,layer in layers.items()}};row['joint_cross_minus_same']=row['Joint cross']-row['Joint same'];readout.append(row)
    for name,layer in layers.items():
        if name.startswith('Joint'):continue
        q=s[s.layer==layer];bg=q[q['class']=='unannotated_background'].relative_rms.median()
        for category in categories:
            g=q[q['class']==category];spatial.append(dict(destination=stage,source=name,category=category,n=len(g),spatial_variation=g.relative_spatial_variation.median(),target_to_background_RMS=g.relative_rms.median()/max(bg,1e-8)))
readout=pd.DataFrame(readout);readout.to_csv(out/'source_readout.csv',index=False);pd.DataFrame(spatial).to_csv(out/'source_spatial.csv',index=False)
fields=['RGB','IR same aligned','IR cross raw','Joint same','Joint cross']
fig,axs=plt.subplots(1,3,figsize=(15,5.2),constrained_layout=True)
for ax,task,title in zip(axs,tasks,['Fire / background','Person / background','Fire / person']):
    z=readout[readout.task==task].set_index('destination').loc[stages,fields].to_numpy();im=ax.imshow(z,cmap='YlGnBu',vmin=50,vmax=100,aspect='auto');ax.set_xticks(range(len(fields)),fields,rotation=38,ha='right');ax.set_yticks(range(4),stages);ax.set_title(title)
    for i in range(4):
        for j in range(len(fields)):ax.text(j,i,f'{z[i,j]:.1f}',ha='center',va='center',color='white' if z[i,j]>=82 else 'black')
fig.colorbar(im,ax=axs,label='TEST balanced accuracy (%)');fig.suptitle('Frozen C backbone: same-layer vs preceding IR source, 16-dim linear probes',fontsize=15);fig.savefig(out/'source_readout.png',dpi=155);plt.close(fig)

local=root/'local_full/paired_local.csv'
if local.is_file():
    d=pd.read_csv(local);result=[]
    for stage,x in d.groupby('stage'):
        b=x[x.condition=='baseline'].sort_values('frame').set_index('frame');t=x[x.condition=='target'].sort_values('frame').set_index('frame');g=x[x.condition=='background'].sort_values('frame').set_index('frame')
        assert b.index.equals(t.index) and b.index.equals(g.index) and (b.eligible==t.eligible).all() and (b.dose==g.dose).all() and (b.cells==g.cells).all()
        ok=b.eligible&(b.dose>1e-9)
        for category in ('fire','person'):
            for sizebin in ('all','tiny','small','medium','large'):
                mask=ok&(b.category==category)&((b['size']==sizebin) if sizebin!='all' else True);q=mask&(b.max_iou>=.5)&(t.max_iou>=.5)&(g.max_iou>=.5)
                ts=t.score-b.score;gs=g.score-b.score;ti=t.max_iou-b.max_iou;gi=g.max_iou-b.max_iou
                result.append(dict(stage=stage,model=b.model.iloc[0],category=category,size=sizebin,n=int(mask.sum()),common_qualified=int(q.sum()),baseline_hits=int((mask&b.hit).sum()),target_hits=int((mask&t.hit).sum()),background_hits=int((mask&g.hit).sum()),target_lost=int((mask&b.hit&~t.hit).sum()),background_lost=int((mask&b.hit&~g.hit).sum()),target_gained=int((mask&~b.hit&t.hit).sum()),background_gained=int((mask&~b.hit&g.hit).sum()),target_score_delta_mean=ts[q].mean(),background_score_delta_mean=gs[q].mean(),target_vs_background_score_mean=(ts[q]-gs[q]).mean(),target_score_delta_median=ts[q].median(),background_score_delta_median=gs[q].median(),target_iou_delta_mean=ti[mask].mean(),background_iou_delta_mean=gi[mask].mean(),target_more_score_drop=int((q&(ts<gs)).sum()),background_more_score_drop=int((q&(ts>gs)).sum()),dose_median=b.loc[mask,'dose'].median(),cells_median=b.loc[mask,'cells'].median()))
    results=pd.DataFrame(result);results.to_csv(out/'local_effect.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,cat in zip(axs,('fire','person')):
        q=results[(results.category==cat)&(results['size']=='all')].set_index('stage').loc[stages];x=np.arange(4);w=.34
        ax.bar(x-w/2,q.target_score_delta_mean,w,label='Target patch',color='#16828c');ax.bar(x+w/2,q.background_score_delta_mean,w,label='Matched background',color='#d38a63');ax.axhline(0,color='#444',lw=.8);ax.set_xticks(x,stages);ax.set_ylabel('Mean change in qualified class score');ax.set_title(cat.title());ax.legend()
    fig.suptitle('Equal grid-cell count and perturbation L2 dose; one annotated target per frame',fontsize=14);fig.savefig(out/'local_score_effect.png',dpi=150);plt.close(fig)
    print('LOCAL',len(results),'rows')
print('COMPLETE',out)
