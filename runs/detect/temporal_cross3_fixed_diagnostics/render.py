"""Render representative fixed-layout gains and losses with shared baselines."""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path('/home/huangxinxin/undergraduate-github')
sys.path.insert(0,str(ROOT))
from tools.ratio2_complement_runtime import configure_cuda_visibility,check_cuda_visibility
uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
configure_cuda_visibility(uuid,True,cpu=False)

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import box_iou

torch.set_num_threads(2)
check_cuda_visibility(uuid,torch.cuda.device_count())
device=torch.device('cuda:0')
full=Path(sys.argv[1]).resolve()
out=full/'summary'
batchroot=ROOT/'runs/detect/temporal19_20261215_223002_WyTgo4x7'
newroot=ROOT/'runs/detect/temporal19_cross6_20261218'
fixedroot=ROOT/'runs/detect/temporal19_cross3_fixed_20261219'
models=[('C',batchroot/'temporal_feature_up'),('D',batchroot/'temporal_cross_all'),('E',batchroot/'temporal_input_up')]+[(m,newroot/m) for m in ('three','two_three_five')]+[(m,fixedroot/m) for m in ('two_fixed','two_five_fixed','two_four_fixed')]
pair=pd.read_csv(out/'paired_targets.csv')
chosen=[]
for category,cases in [('fire',[('C','two_four_fixed'),('two_five_fixed','two_fixed')]),('person',[('two_fixed','C'),('two_four_fixed','two_fixed')])]:
    for winner,loser in cases:
        h=pair[(pair['class']==category)&pair[f'{winner}_hit']&~pair[f'{loser}_hit']].copy()
        # Select near the median target size from each prespecified gain/loss cohort.
        if len(h)==0: continue
        h['distance']=np.abs(np.log(h.area)-np.log(h.area.median()))
        row=h.sort_values(['distance','frame','target']).iloc[0].to_dict()
        row.update(winner=winner,loser=loser,scale=row[f'{winner}_best_raw_stage'])
        chosen.append(row)
paths=[str(Path(r['frame']).relative_to(Path(r['frame']).parents[1]).with_suffix('')) for r in chosen]
source=out/'examples.txt';source.write_text('\n'.join(dict.fromkeys(paths))+'\n')

def normalize(x):
    z=x[0].float().square().mean(0).sqrt().cpu().numpy()
    lo,hi=np.percentile(z,(5,99))
    return np.clip((z-lo)/max(hi-lo,1e-8),0,1)


figures={}
for m,run in models:
    cfg=yaml.safe_load((run/'args.yaml').read_text())['data']
    model=YOLO(str(run/'weights/best.pt')).model.float().eval().to(device);model.fuse(verbose=False)
    cache={};handles=[]
    for p,neck_i in zip(range(2,6),(18,21,24,27)):
        module=model.fusion_convs[f'p{p}']
        source_p=int(getattr(module,'ir_stage',f'p{p}')[1:])
        index=(0,2,4,6,8)[source_p-1]
        hooks={'IR source':model.backbone_ir[index],'Fused':module,'Neck':model.model[neck_i]}
        for name,mod in hooks.items():
            handles.append(mod.register_forward_hook(lambda _,x,y,k=(p,name):cache.__setitem__(k,y.detach())))
    v=DetectionValidator(save_dir=out,args={'split':'test','imgsz':[480,640],'batch':1,'workers':0,'half':False,'conf':.001,'iou':.7,'max_det':300,'rect':True,'plots':False})
    v.device,v.training,v.stride=device,False,32
    v.data={**cfg,'test':str(source),'cache_dir':str(out/'example_cache')}
    loader=v.get_dataloader(str(source),1)
    with torch.inference_mode():
        for b in loader:
            b=v.preprocess(b);cache.clear();o=model(b['img']);pred=v.postprocess(o[0].clone());prep=v._prepare_batch(0,b)
            key=Path(b['im_file'][0]).stem
            for row in chosen:
                if Path(row['frame']).stem!=key:continue
                idx=int(row['target']);box=prep['bbox'][idx].cpu().numpy();c=int(prep['cls'][idx]);p=int(row['scale'][1:])
                feature={name:normalize(cache[(p,name)]) for name in ('IR source','Fused','Neck')}
                feature['Head probability']=o[1][p-2][0,-2+c].sigmoid().cpu().numpy()
                predn=v._prepare_pred(pred[0],prep)
                candidates=predn[(predn[:,5]==c)&(predn[:,4]>=.25)]
                keep=None
                if len(candidates):
                    ious=box_iou(torch.as_tensor(box,device=device)[None],candidates[:,:4])[0];j=int(ious.argmax())
                    if ious[j]>=.5:keep=candidates[j,:4].cpu().numpy()
                figures[(key,idx,m)]={'maps':feature,'box':box,'matched':keep,'source':getattr(model.fusion_convs[f'p{p}'],'ir_stage',f'p{p}').upper()}
    for h in handles:h.remove()
    del model
    torch.cuda.empty_cache()

colors={m:'#555555' for m,_ in models};colors.update(D='#166d87',E='#b2692b',two_five='#007b81',two_four='#b23c36')
for i,row in enumerate(chosen):
    key=Path(row['frame']).stem;idx=int(row['target']);p=row['scale'];fig,axes=plt.subplots(len(models),5,figsize=(15,20))
    visible=cv2.cvtColor(cv2.imread(row['frame']),cv2.COLOR_BGR2RGB)
    for j,(m,_) in enumerate(models):
        v=figures[(key,idx,m)];x1,y1,x2,y2=v['box'];w=x2-x1;h=y2-y1;cx=(x1+x2)/2;cy=(y1+y2)/2
        r=max(38.,1.8*w,1.8*h)
        for k,name in enumerate(('Detection','IR source','Fused','Neck','Head probability')):
            ax=axes[j,k]
            if name=='Detection':ax.imshow(visible,extent=(0,640,480,0))
            else:ax.imshow(v['maps'][name],extent=(0,640,480,0),interpolation='nearest',cmap='magma',vmin=0,vmax=1)
            ax.add_patch(Rectangle((x1,y1),w,h,fill=False,edgecolor='#00ff67',lw=1.7))
            if name=='Detection' and v['matched'] is not None:
                bx=v['matched'];ax.add_patch(Rectangle((bx[0],bx[1]),bx[2]-bx[0],bx[3]-bx[1],fill=False,edgecolor='cyan',ls='--',lw=1.7))
            if name=='Detection': title=f'{m}: {"hit" if row[f"{m}_hit"] else "miss"} | score {row[f"{m}_qualified_score"]:.3f}\nmax IoU {row[f"{m}_max_raw_iou"]:.3f}'
            elif name=='IR source':title=f'{m} IR {v["source"]} RMS'
            else:title=f'{name} {p}'
            ax.set(xlim=(max(0,cx-r),min(640,cx+r)),ylim=(min(480,cy+r),max(0,cy-r)),title=title)
            ax.title.set_color(colors[m]);ax.axis('off')
    fig.suptitle(f'{key} | {row["class"]} #{idx} | {row["winner"]} found, {row["loser"]} missed | destination {p}\nGreen: GT; cyan: matched detection. RMS panels independently scaled (5–99th percentile); Head probabilities on [0,1].',fontsize=14,y=.997)
    fig.tight_layout(rect=(0,0,1,.965));fig.savefig(out/f'example_{i+1}_{row["class"]}.png',dpi=150);plt.close(fig)
(out/'example_selection.json').write_text(json.dumps(chosen,indent=2,default=lambda x:x.item()))
print('Rendered',len(chosen),'paired TEST examples')
