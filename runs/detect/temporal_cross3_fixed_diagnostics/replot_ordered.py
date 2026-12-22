"""Regenerate existing comparison figures with single-, double-, triple-cross ordering."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
out=Path(sys.argv[1]).resolve()
flow=pd.read_csv(out/'fusion_readout.csv')
size=pd.read_csv(out/'coco_size.csv')
sp=pd.read_csv(out/'spatial_summary.csv')
official=pd.read_csv(out/'official_comparison.csv')
dual_modes=('C','D','E','two_fixed','three','two_three','two_three_repeat','two_four_fixed','two_five_fixed','two_three_four','two_three_four_repeat','two_three_five')
new_modes=dual_modes[3:]
tasks=['fire_background','person_background','fire_person']
stages=['RGB source','IR source','IR aligned','Joint','Fused','Neck','Cls head','Box head']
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
        for boundary in (2.5,4.5,8.5): ax.axhline(boundary,color='white',lw=3)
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
    for boundary in (2.5,4.5,8.5): ax.axhline(boundary,color='white',lw=3)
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
